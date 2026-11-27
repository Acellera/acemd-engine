/* ACEMD engine: C API (libacemd5.so), used by python/acemd_engine through ctypes.
 *
 * Every function returning int returns 0 on success and -1 on error; acemd5_last_error() then gives the message
 * (per thread). Errors never terminate the process. Arrays are copied on the call; names and meanings are those of
 * src/engine_input.cpp (types: 'f' float64, 'l' int64; row-major, little-endian).
 *
 *   acemd5_set_log_callback(cb)       engine log lines (without the newline) go to cb; NULL: stdout
 *   h = acemd5_create(device)         select the CUDA device (-1: current) and start an empty input
 *   acemd5_set_array(h, name, type, rank, shape, data)
 *   acemd5_set_string(h, name, value)
 *   acemd5_initialize(h)              build the simulation from the input (setup, mesh design, ...)
 *   acemd5_run(h)                     minimisation and MD as configured, writing all outputs
 *   acemd5_get_state(h, pos, vel, box, tilt, step)   positions (A, unwrapped) and velocities (A/AKMA), n x 3 each;
 *                                     box diagonal and tilt (b.x, c.x, c.y), 3 each; step (any pointer may be NULL)
 *   acemd5_destroy(h)
 */
#ifndef ACEMD5_CAPI_H
#define ACEMD5_CAPI_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct acemd5_engine acemd5_engine;
typedef void (*acemd5_log_callback)(const char* line);

int acemd5_api_version(void);
const char* acemd5_last_error(void);
void acemd5_set_log_callback(acemd5_log_callback cb);
acemd5_engine* acemd5_create(int device);
int acemd5_set_array(acemd5_engine* h, const char* name, char type, int rank, const uint64_t* shape, const void* data);
int acemd5_set_string(acemd5_engine* h, const char* name, const char* value);
int acemd5_initialize(acemd5_engine* h);
int acemd5_run(acemd5_engine* h);
int acemd5_natoms(acemd5_engine* h);
int acemd5_get_state(acemd5_engine* h, double* positions, double* velocities, double* box, double* tilt, int64_t* step);
void acemd5_destroy(acemd5_engine* h);

#ifdef __cplusplus
}
#endif
#endif
