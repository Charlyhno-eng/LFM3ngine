#include "engine_module.h"

__attribute__((visibility("default")))
const MiniEngineApi mini_engine_api_v1 = {
    .open = mini_open,
    .close = mini_close,
    .reset = mini_reset,
    .generate = mini_generate,
};
