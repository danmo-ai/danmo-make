/* mlx-c forward-declares two handle structs before defining them:
 * `device.h` declares `mlx_vector_string` and `stream.h` declares
 * `mlx_vector_stream`, while `vector.h` defines both. libclang 18 (the
 * Ubuntu runner toolchain) hands bindgen the incomplete declaration for a
 * type it first saw as a forward declaration, so the generated Rust type
 * silently loses its `ctx` field (and becomes one byte wide), which breaks
 * both the build and the C ABI. Pulling the defining header in first makes
 * the definition the first declaration bindgen sees.
 *
 * Keep `mlx.h` after it: the later `#include "mlx/c/vector.h"` is a no-op
 * through its include guard, and the generated bindings are identical apart
 * from the order of the emitted items.
 */
#include "mlx/c/vector.h"
#include "mlx/c/mlx.h"
