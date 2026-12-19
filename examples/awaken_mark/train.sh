#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 EngineAI
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec python -m examples.awaken_mark.train "$@"
