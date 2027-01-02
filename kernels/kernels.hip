// Device code of the engine. build.rs compiles this file, with all it includes, into one code object, which is
// loaded with hipModuleLoadData. A new file has to be listed here.
// Every kernel is extern "C" so the host can find it by name. Each one has a typed wrapper in src/hip/, in
// the file of the same name: change a parameter list here and there together.
//
// In each file the plain kernels come first: one token, one job each. The faster forms of them come after.
// Kernels that use wave_sum / wave_max need 32 lanes per wave and a block size that is a multiple of 32.
#include "common.hip"
#include "hc.hip"
#include "products.hip"
#include "gdn.hip"
#include "experts.hip"
#include "expert_products.hip"
#include "attention.hip"
#include "engram.hip"
#include "vision.hip"
#include "nano_streams.hip"
#include "nano_gdp.hip"
#include "nano_attention.hip"
#include "nano_experts.hip"
#include "nano_vision.hip"
