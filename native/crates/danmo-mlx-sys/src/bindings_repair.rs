//! Repairs bindgen output that lost an `mlx-c` handle's `ctx` field.
//!
//! This module is compiled twice: by `build.rs` (through `#[path]`) to fix the
//! generated bindings, and under `#[cfg(test)]` so the rewriting is covered by
//! `cargo test`. On a host whose libclang is new enough the rewrite never
//! fires, so the unit tests are the only place the broken shape is exercised.

/// mlx-c handle structs that its headers forward-declare before defining them.
///
/// `mlx/c/device.h` forward-declares `mlx_vector_string` and `mlx/c/stream.h`
/// forward-declares `mlx_vector_stream` (both "to avoid circular references");
/// `mlx/c/vector.h` defines the `{ void* ctx; }` bodies later. bindgen asks
/// libclang for the declaration behind the type, and libclang < 19 answers with
/// the forward declaration, so bindgen emits the handle as a zero-sized struct
/// with an `_address` byte instead of the `ctx` pointer. Including
/// `mlx/c/vector.h` first does not help: it pulls `stream.h`, which pulls the
/// offending `device.h` before its own definition.
const FORWARD_DECLARED_HANDLES: &[&str] = &["mlx_vector_string_", "mlx_vector_stream_"];

/// A bindgen zero-sized struct body, whatever blob width it picked.
const PLACEHOLDER: &str = "pub _address:";

/// The real body of every mlx-c handle struct.
const HANDLE_FIELD: &str = "pub ctx: *mut ::std::os::raw::c_void,";

/// Give the handle structs above their real `{ void* ctx; }` body.
///
/// A zero-sized handle is not cosmetic: the type is passed and returned by
/// value, so a one-byte struct corrupts the handle instead of carrying it.
/// Every other handle mlx-c emits already has its `ctx` pointer; hitting an
/// unexpected zero-sized struct means a new forward declaration appeared, so
/// fail loud instead of shipping a wrong-sized type.
pub fn repair_forward_declared_handles(bindings: &str) -> String {
    let mut repaired = String::with_capacity(bindings.len());
    let mut current = "";
    for line in bindings.lines() {
        if let Some(rest) = line.trim_start().strip_prefix("pub struct ") {
            current = rest
                .split(|c: char| c == ' ' || c == '{')
                .next()
                .unwrap_or_default();
        }
        if line.trim_start().starts_with(PLACEHOLDER) {
            assert!(
                FORWARD_DECLARED_HANDLES.contains(&current),
                "bindgen generated a zero-sized handle struct `{current}`: it is \
                 forward-declared in an mlx-c header before being defined. Add it \
                 to FORWARD_DECLARED_HANDLES so the `ctx` field is restored."
            );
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
        assert!(!repaired.contains(PLACEHOLDER), "{repaired}");
        assert_eq!(repaired.matches(HANDLE_FIELD).count(), 2, "{repaired}");
        assert!(repaired.contains("pub struct mlx_vector_string_ {\n    pub ctx"));
        assert!(repaired.contains("pub struct mlx_vector_stream_ {\n    pub ctx"));
        // Declarations around the structs are untouched.
        assert!(repaired.contains("pub fn mlx_vector_string_new_data("));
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

    #[test]
    #[should_panic(expected = "mlx_unknown_handle_")]
    fn rejects_a_forward_declaration_that_is_not_listed() {
        let bindings = "\
pub struct mlx_unknown_handle_ {
    pub _address: [u8; 1],
}
";
        repair_forward_declared_handles(bindings);
    }
}
