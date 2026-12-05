//! Repairs bindgen output that lost an `mlx-c` handle's `ctx` field.
//!
//! This module is compiled twice: by `build.rs` (through `#[path]`) to fix the
//! generated bindings, and under `#[cfg(test)]` so the rewriting is covered by
//! `cargo test`. On a host whose libclang is new enough the rewrite never
//! fires, so the unit tests are the only place the broken shape is exercised.

/// A bindgen placeholder for a struct it could not lay out, whatever blob
/// width it picked.
const PLACEHOLDER_FIELD: &str = "pub _address:";

/// The real body of every mlx-c handle struct.
const HANDLE_FIELD: &str = "pub ctx: *mut ::std::os::raw::c_void,";

/// Give forward-declared mlx-c handles their real `{ void* ctx; }` body.
///
/// `mlx/c/device.h` forward-declares `mlx_vector_string` and `mlx/c/stream.h`
/// forward-declares `mlx_vector_stream` (both "to avoid circular references");
/// `mlx/c/vector.h` defines the bodies later. bindgen asks libclang for the
/// declaration behind the type, and libclang < 19 answers with the forward
/// declaration, so the handle is generated as a zero-sized struct with an
/// `_address` byte. Including `mlx/c/vector.h` first does not help: it pulls
/// `stream.h`, which pulls the offending `device.h` before its own definition.
///
/// A zero-sized handle is not cosmetic: the type is passed and returned by
/// value, so a one-byte struct corrupts the pointer instead of carrying it.
/// Every mlx-c handle is `{ void* ctx; }`, so any allowlisted `mlx_*_` struct
/// bindgen could not lay out is a handle that lost its field and gets it back.
///
/// Structs from other headers keep bindgen's placeholder: libclang < 19 loses
/// forward-declared libc types the same way (`_IO_FILE`), but those only appear
/// behind pointers here, so rewriting them would assert a layout we cannot know.
pub fn repair_forward_declared_handles(bindings: &str) -> String {
    let mut repaired = String::with_capacity(bindings.len());
    let mut current: Option<&str> = None;
    for line in bindings.lines() {
        if let Some(rest) = line.trim_start().strip_prefix("pub struct ") {
            current = Some(
                rest.split(|c: char| c == ' ' || c == '{')
                    .next()
                    .unwrap_or_default(),
            );
        }
        let is_mlx_handle = current.is_some_and(|name| {
            name.starts_with("mlx_") && name.ends_with('_') && name.len() > "mlx__".len()
        });
        if is_mlx_handle && line.trim_start().starts_with(PLACEHOLDER_FIELD) {
            let indent = &line[..line.len() - line.trim_start().len()];
            repaired.push_str(indent);
            repaired.push_str(HANDLE_FIELD);
            repaired.push('\n');
            continue;
        }
        repaired.push_str(line);
        repaired.push('\n');
    }
    repaired
}

#[cfg(test)]
mod tests {
    use super::*;

    const BROKEN: &str = "\
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_vector_string_ {
    pub _address: [u8; 1],
}
extern \"C\" {
    pub fn mlx_vector_string_new_data(
        data: *mut *const ::std::os::raw::c_char,
        size: usize,
    ) -> mlx_vector_string;
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_vector_stream_ {
    pub _address: [u8; 1],
}
";

    #[test]
    fn restores_the_context_pointer_on_both_forward_declared_handles() {
        let repaired = repair_forward_declared_handles(BROKEN);
        assert!(!repaired.contains(PLACEHOLDER_FIELD), "{repaired}");
        assert_eq!(repaired.matches(HANDLE_FIELD).count(), 2, "{repaired}");
        assert!(repaired.contains("pub struct mlx_vector_string_ {\n    pub ctx"));
        assert!(repaired.contains("pub struct mlx_vector_stream_ {\n    pub ctx"));
        // The declarations around the structs are untouched.
        assert!(repaired.contains("pub fn mlx_vector_string_new_data("));
    }

    #[test]
    fn leaves_mlx_value_structs_alone() {
        let bindings = "\
pub struct mlx_optional_int_ {
    pub value: ::std::os::raw::c_int,
    pub has_value: bool,
}
";
        assert_eq!(repair_forward_declared_handles(bindings), bindings);
    }

    #[test]
    fn leaves_forward_declared_libc_types_alone() {
        // libclang < 19 loses `_IO_FILE` the same way, but it is only used
        // behind a pointer here, so its placeholder stays as bindgen wrote it.
        let bindings = "\
pub struct _IO_FILE {
    pub _address: [u8; 1],
}
";
        assert_eq!(repair_forward_declared_handles(bindings), bindings);
    }

    #[test]
    fn leaves_correct_bindings_alone() {
        let bindings = "\
pub struct mlx_vector_string_ {
    pub ctx: *mut ::std::os::raw::c_void,
}
";
        assert_eq!(repair_forward_declared_handles(bindings), bindings);
    }
}
