// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
// The legacy DeepSeek loader's names for the shared exact file reads (tsg_file_reads.h), kept until it is deleted.
#pragma once

#include "tsg_file_reads.h"

namespace tsg_dsv4 {
using tsg_files::file_read_attempt;
using tsg_files::exact_read_result;
using tsg_files::exact_read_retry;
using tsg_files::transient_file_read_error;
using tsg_files::read_range_exact;
using tsg_files::fread_at;
using tsg_files::format_exact_read_failure;
using tsg_files::exact_read_failure;
#if !defined(_WIN32)
using tsg_files::pread_at;
#endif
} // namespace tsg_dsv4
