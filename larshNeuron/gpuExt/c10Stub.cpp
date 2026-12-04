// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 The Board of Regents of the University of Oklahoma
// Software copyright license only; no express or implied patent rights granted.
// See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

// C10 linker stub for Windows PyTorch ROCm extension compilation.
// Compiled only on Windows + AMD ROCm (never on Linux or NVIDIA CUDA).
#include <cstdint>
#include <string>

#ifndef _MSC_VER
#define LARSH_DLLEXPORT
#else
#define LARSH_DLLEXPORT __declspec(dllexport)
#endif

namespace c10 {
    struct SourceLocation {
        const char* file;
        uint32_t line;
    };

    class LARSH_DLLEXPORT Error {
    public:
        Error(SourceLocation loc, std::string msg)
            : file_(loc.file), line_(loc.line), msg_(msg) {}
        virtual ~Error() = default;
    private:
        const char* file_;
        uint32_t line_;
        std::string msg_;
    };

    class LARSH_DLLEXPORT ValueError : public Error {
    public:
        ValueError(SourceLocation loc, std::string msg) : Error(loc, msg) {}
    };
}
