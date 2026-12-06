use std::{
    fs, io,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!(".{name}.{}.{}.{suffix}", std::process::id(), NEXT_FILE.fetch_add(1, Ordering::Relaxed)))
}

pub fn replace_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if path.exists() && !path.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "output path is not a file"));
    }

    let temp = sibling(path, "tmp");
    let backup = sibling(path, "bak");
    let mut file = fs::File::create(&temp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);

    if !path.exists() {
        return fs::rename(temp, path);
    }

    if fs::rename(&temp, path).is_ok() {
        return Ok(());
    }

    fs::rename(path, &backup)?;
    if let Err(error) = fs::rename(&temp, path) {
        let _ = fs::rename(&backup, path);
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    let _ = fs::remove_file(backup);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::replace_file;

    #[test]
    fn replaces_existing_file() {
        let path = std::env::temp_dir().join(format!("pof-tools-safe-write-{}.tmp", std::process::id()));
        std::fs::write(&path, b"old").unwrap();
        replace_file(&path, b"new").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_existing_directory_without_replacing_it() {
        let path = std::env::temp_dir().join(format!("pof-tools-safe-write-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();

        assert!(replace_file(&path, b"hostile").is_err());
        assert!(path.is_dir());

        std::fs::remove_dir(path).unwrap();
    }

    #[test]
    fn repeated_replacement_leaves_only_the_destination() {
        let dir = std::env::temp_dir().join(format!("pof-tools-safe-write-repeat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("model.pof");

        replace_file(&path, b"first").unwrap();
        replace_file(&path, b"second").unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn missing_parent_fails_without_creating_output() {
        let dir = std::env::temp_dir().join(format!("pof-tools-safe-write-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("model.pof");

        assert!(replace_file(&path, b"data").is_err());
        assert!(!path.exists());
    }

    #[test]
    fn concurrent_replacements_of_one_file_all_complete_cleanly() {
        const WRITERS: usize = 32;
        let dir = std::env::temp_dir().join(format!("pof-tools-safe-write-concurrent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = std::sync::Arc::new(dir.join("model.pof"));
        std::fs::write(path.as_ref(), b"seed").unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(WRITERS));

        let handles = (0..WRITERS)
            .map(|writer| {
                let path = path.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    let payload = vec![writer as u8; 32];
                    barrier.wait();
                    (payload.clone(), replace_file(&path, &payload))
                })
            })
            .collect::<Vec<_>>();
        let results = handles.into_iter().map(|handle| handle.join().unwrap()).collect::<Vec<_>>();
        let final_bytes = std::fs::read(path.as_ref()).unwrap();
        let entry_count = std::fs::read_dir(&dir).unwrap().count();
        std::fs::remove_dir_all(dir).unwrap();

        assert!(results.iter().all(|(_, result)| result.is_ok()));
        assert!(results.iter().any(|(payload, _)| payload == &final_bytes));
        assert_eq!(entry_count, 1);
    }
}
