#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

// mlx-c handles are `struct X_ { void* ctx; }`, and these two are passed and
// returned by value. libclang < 19 hands bindgen the forward declaration for
// them, which yields a one-byte `_address` placeholder; the build script
// restores the `ctx` field (`bindings_repair`). Assert the ABI here so a
// regression is a compile error instead of a corrupted handle at run time.
const _: () = assert!(
    std::mem::size_of::<mlx_vector_string>() == std::mem::size_of::<*mut std::ffi::c_void>()
);
const _: () = assert!(
    std::mem::size_of::<mlx_vector_stream>() == std::mem::size_of::<*mut std::ffi::c_void>()
);

#[cfg(test)]
#[path = "bindings_repair.rs"]
mod bindings_repair;
