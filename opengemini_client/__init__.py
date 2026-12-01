# Copyright 2024 openGemini Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
from typing import TYPE_CHECKING

from .client_impl import OpenGeminiDBClient as Client

from .models import (
    Address,
    AuthConfig,
    AuthType,
    BatchConfig,
    BatchPoints,
    Config,
    KeyValue,
    Point,
    Precision,
    Query,
    QueryResult,
    RetentionPolicy,
    RpConfig,
    Series,
    SeriesResult,
    TlsConfig,
    ValuesResult
)

from .measurement import (
    FieldType,
    ShardType,
    IndexType,
    EngineType,
    ComparisonOperator,
    Measurement,
    MeasurementCondition
)

if TYPE_CHECKING:
    from .async_client_impl import AsyncOpenGeminiDBClient as AsyncClient

# httpx is an optional dependency, so the async client is imported on first use
_LAZY_IMPORTS = {
    "AsyncClient": (".async_client_impl", "AsyncOpenGeminiDBClient"),
}


def __getattr__(name):
    """
    import AsyncClient lazily, it is the only public name which requires httpx
    """
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = target
    try:
        module = importlib.import_module(module_name, __name__)
    except ModuleNotFoundError as exc:
        raise ImportError(
            "async client requires the optional dependency httpx, "
            "install it with: pip install 'opengemini_client[async]'"
        ) from exc

    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_IMPORTS))
