//! Targets without files or time zones: enough for the in-memory library to build.

use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

fn unsupported<T>() -> Result<T> {
    Err(Error::new(ErrorKind::Unsupported, "no file support on this target"))
}

/// Converts Unix seconds to UTC days since 1970-01-01.
pub fn local_day(secs: i64) -> i32 {
    secs.div_euclid(86_400) as i32
}

/// Bare `wasm32` traps on clock reads, so none is offered.
pub(super) fn unix_now_secs() -> Option<i64> {
    None
}

pub(super) fn monotonic_ns() -> Option<u64> {
    None
}

/// Never constructed here.
pub struct Map(());

impl Map {
    pub fn new(_: &File) -> Result<Self> {
        unsupported()
    }
}

impl std::ops::Deref for Map {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &[]
    }
}

pub fn read_exact_at(_: &File, _: &mut [u8], _: u64) -> Result<()> {
    unsupported()
}

pub(crate) fn write_all_at(_: &File, _: &[u8], _: u64) -> Result<()> {
    unsupported()
}

pub(crate) fn lock_exclusive(_: &File) -> Result<()> {
    unsupported()
}

pub fn file_identity(_: &Path) -> Result<Option<(u64, u64)>> {
    unsupported()
}

pub fn file_identity_handle(_: &File) -> Result<(u64, u64)> {
    unsupported()
}

pub fn private_options() -> OpenOptions {
    OpenOptions::new()
}

pub fn sync_dir(_: &Path) -> Result<()> {
    unsupported()
}

pub(crate) fn rename(_: &Path, _: &Path) -> Result<()> {
    unsupported()
}
