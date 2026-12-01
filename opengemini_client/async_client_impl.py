# Copyright 2025 openGemini Authors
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

"""
async client module, based on httpx.AsyncClient

The public methods mirror OpenGeminiDBClient one by one, they are coroutines, so a
web framework such as FastAPI can await them without blocking the event loop.
"""
# the sync and the async client intentionally share the same structure
# pylint: disable=duplicate-code

import gzip
import io
import itertools
import ssl
from http import HTTPStatus
from typing import Dict, List, Optional, Union

import grpc
import httpx
from requests import HTTPError

from opengemini_client import grpc_client
from opengemini_client.client_impl import check_config, resolve_query_body
from opengemini_client.measurement import Measurement, MeasurementCondition
from opengemini_client.models import Config, BatchPoints, Query, QueryResult, RpConfig, \
    ValuesResult, KeyValue, GrpcConfig, TlsConfig
from opengemini_client.request_headers import build_request_headers
from opengemini_client.url_const import UrlConst


class AsyncOpenGeminiDBClient:
    """
    async openGemini client

    Usage::

        async with AsyncOpenGeminiDBClient(Config(address=[Address(host='127.0.0.1', port=8086)])) as cli:
            qr = await cli.query(Query(database='db0', command='select * from m0', retention_policy=''))
    """

    def __init__(self, config: Config, http2: bool = False, limits: httpx.Limits = None,
                 transport: httpx.AsyncBaseTransport = None):
        """
        :param config: client config, the same object used by the sync client
        :param http2: enable http/2, it requires the optional h2 package and a cluster supporting http/2
        :param limits: connection pool limits, defaults to httpx defaults (100 connections / 20 keepalive)
        :param transport: custom transport, mainly for tests (httpx.MockTransport)
        """
        self.config = check_config(config)
        protocol = "http://"
        verify = True
        if self.config.tls_enabled:
            protocol = "https://"
            verify = self._build_tls_verify(self.config.tls_config)

        self.endpoints = [f"{protocol}{addr.host}:{addr.port}" for addr in self.config.address]
        self.endpoints_iter = itertools.cycle(self.endpoints)

        # grpc channels are created lazily and cached per endpoint, so concurrent writes
        # reuse the same http/2 connection
        self._grpc_channels: Dict[str, grpc.aio.Channel] = {}
        self._grpc_credentials = None
        if self.config.grpc_config is not None:
            self.grpc_endpoints = [f"{addr.host}:{addr.port}" for addr in self.config.grpc_config.address]
            self.grpc_endpoints_iter = itertools.cycle(self.grpc_endpoints)
            # read the tls files once, never block the event loop on file io
            self._grpc_credentials = self._load_grpc_credentials(self.config.grpc_config)

        self._timeout = httpx.Timeout(
            connect=self.config.connection_timeout.total_seconds(),
            read=self.config.timeout.total_seconds(),
            write=self.config.timeout.total_seconds(),
            pool=self.config.connection_timeout.total_seconds(),
        )
        client_options = {
            "verify": verify,
            "timeout": self._timeout,
            "http2": http2,
            "transport": transport,
        }
        if limits is not None:
            client_options["limits"] = limits
        self.client = httpx.AsyncClient(**client_options)

    @staticmethod
    def _build_tls_verify(tls_config: Optional[TlsConfig]) -> Union[bool, ssl.SSLContext]:
        """
        build the verify argument of httpx.AsyncClient

        the cert parameter is deprecated since httpx 0.28, so the ca bundle and the client
        certificate chain are both configured on one ssl.SSLContext
        """
        if tls_config is None:
            return True
        if not (tls_config.ca_file or tls_config.cert_file or tls_config.insecure_skip_verify):
            return True

        context = ssl.create_default_context(cafile=tls_config.ca_file or None)
        if tls_config.cert_file:
            # a combined cert+key pem file is supported when key_file is empty
            context.load_cert_chain(certfile=tls_config.cert_file, keyfile=tls_config.key_file or None)
        if tls_config.insecure_skip_verify:
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
        return context

    async def close(self):
        channels = list(self._grpc_channels.values())
        self._grpc_channels.clear()
        try:
            for channel in channels:
                await channel.close()
        finally:
            await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb):
        await self.close()

    def _get_server_url(self):
        return next(self.endpoints_iter)

    def _get_grpc_server_url(self):
        return next(self.grpc_endpoints_iter)

    @classmethod
    def _load_grpc_credentials(cls, grpc_config: GrpcConfig) -> Optional[grpc.ChannelCredentials]:
        if not grpc_config.tls_enable:
            return None
        tls_config = grpc_config.tls_config if grpc_config.tls_config is not None else TlsConfig()
        return grpc.ssl_channel_credentials(
            root_certificates=cls._read_tls_file(tls_config.ca_file, 'ca_file'),
            private_key=cls._read_tls_file(tls_config.key_file, 'key_file'),
            certificate_chain=cls._read_tls_file(tls_config.cert_file, 'cert_file'),
        )

    @staticmethod
    def _read_tls_file(path: str, name: str) -> Optional[bytes]:
        if not path:
            return None
        try:
            with open(path, 'rb') as fd:
                return fd.read()
        except OSError as exc:
            raise ValueError(f"failed to read grpc tls file {name}: {path}") from exc

    def _get_grpc_channel(self) -> grpc.aio.Channel:
        if self.config.grpc_config is None:
            raise ValueError("grpc_config is required to write by grpc")

        server_url = self._get_grpc_server_url()
        channel = self._grpc_channels.get(server_url)
        if channel is None:
            if self._grpc_credentials is None:
                channel = grpc.aio.insecure_channel(server_url)
            else:
                channel = grpc.aio.secure_channel(target=server_url, credentials=self._grpc_credentials)
            self._grpc_channels[server_url] = channel
        return channel

    async def _request(self, method, server_url, url_path, headers=None, body=None,
                       params=None) -> httpx.Response:
        if params is None:
            params = {}
        if self.config.gzip_enabled and body is not None:
            compressed = io.BytesIO()
            with gzip.GzipFile(compresslevel=9, fileobj=compressed, mode='w') as f:
                f.write(body)
            body = compressed.getvalue()

        headers = build_request_headers(self.config, method, url_path, headers,
                                        body_present=body is not None)
        full_url = server_url + url_path
        resp = await self.client.request(method, full_url, content=body, headers=headers,
                                         params=params, timeout=self._timeout)
        if not 200 <= resp.status_code < 300:
            raise HTTPError(f"request error resp, code: {resp.status_code}, body: {resp.text}")
        return resp

    async def _exec_http_request_by_index(self, idx, method, url_path, headers=None,
                                          body=None) -> httpx.Response:
        if idx >= len(self.endpoints) or idx < 0:
            raise ValueError("openGeminiDB client error. Index out of range")
        return await self._request(method, self.endpoints[idx], url_path, headers, body)

    async def ping(self, idx: int):
        resp = await self._exec_http_request_by_index(idx, 'GET', UrlConst.PING)
        if resp.status_code != HTTPStatus.NO_CONTENT:
            raise HTTPError(f"ping error resp, code: {resp.status_code}, body: {resp.text}")

    async def query(self, query: Query) -> QueryResult:
        server_url = self._get_server_url()
        params = {'db': query.database, 'q': query.command, 'rp': query.retention_policy,
                  'epoch': query.precision.epoch()}

        resp = await self._request(method='GET', server_url=server_url, url_path=UrlConst.QUERY,
                                   params=params)
        if resp.status_code == HTTPStatus.OK:
            return resolve_query_body(resp)
        raise HTTPError(f"query error resp, code: {resp.status_code}, body: {resp.text}")

    async def _query_post(self, query: Query) -> QueryResult:
        server_url = self._get_server_url()
        params = {'db': query.database, 'q': query.command, 'rp': query.retention_policy}

        resp = await self._request(method='POST', server_url=server_url, url_path=UrlConst.QUERY,
                                   params=params)
        if resp.status_code == HTTPStatus.OK:
            return resolve_query_body(resp)
        raise HTTPError(f"query_post error resp, code: {resp.status_code}, body: {resp.text}")

    async def write_batch_points(self, database: str, batch_points: BatchPoints, rp: str = ''):
        server_url = self._get_server_url()
        params = {'db': database, 'rp': rp}
        with io.StringIO() as writer:
            for point in batch_points.points:
                if point is None:
                    continue
                writer.write(point.to_string())
                writer.write('\n')
            body = writer.getvalue().encode()
        resp = await self._request(method="POST", server_url=server_url, url_path=UrlConst.WRITE,
                                   params=params, body=body)
        if resp.status_code == HTTPStatus.NO_CONTENT:
            return
        raise HTTPError(f"write_batch_points error resp, code: {resp.status_code}, body: {resp.text}")

    async def write_by_grpc(self, database: str, batch_points: BatchPoints, rp: str = ''):
        grpc_config = self.config.grpc_config
        if grpc_config is None:
            raise ValueError("grpc_config is required to write by grpc")

        username = ''
        password = ''
        if grpc_config.auth_config is not None:
            username = grpc_config.auth_config.username
            password = grpc_config.auth_config.password

        await grpc_client.write_async(
            channel=self._get_grpc_channel(),
            database=database,
            batch_points=batch_points,
            rp=rp,
            username=username,
            password=password,
            timeout=self.config.timeout.total_seconds(),
        )

    async def create_database(self, database: str, rp: RpConfig = None):
        if not database:
            raise ValueError("empty database name")
        query_string = f"CREATE DATABASE {database}"
        if rp:
            query_string += f" WITH DURATION {rp.duration} REPLICATION 1"
            if rp.shard_group_duration:
                query_string += f" SHARD DURATION {rp.shard_group_duration}"
            if rp.index_duration:
                query_string += f" INDEX DURATION {rp.index_duration}"
            if rp.name:
                query_string += f" NAME {rp.name}"
        return await self._query_post(Query(database=database, command=query_string, retention_policy=''))

    async def show_databases(self) -> List[str]:
        query_string = "SHOW DATABASES"
        qr = await self.query(Query(database='', command=query_string, retention_policy=''))
        if not qr.results or not qr.results[0].series:
            return []
        return [val[0] for val in qr.results[0].series[0].values if val]

    async def drop_database(self, database: str):
        if not database:
            raise ValueError("empty database name")
        query_string = f"DROP DATABASE {database}"
        return await self._query_post(Query(database=database, command=query_string, retention_policy=''))

    async def create_retention_policy(self, dbname, rp_config: RpConfig, is_default: bool):
        if not dbname:
            raise ValueError("empty database name")
        if not rp_config:
            raise ValueError("rp_config is required")

        query_string = (f"CREATE RETENTION POLICY {rp_config.name} ON {dbname} DURATION {rp_config.duration}"
                        f" REPLICATION 1")
        if rp_config.shard_group_duration:
            query_string += f" SHARD DURATION {rp_config.shard_group_duration}"
        if rp_config.index_duration:
            query_string += f" INDEX DURATION {rp_config.index_duration}"
        if is_default:
            query_string += " DEFAULT"

        return await self._query_post(Query(database=dbname, command=query_string, retention_policy=''))

    async def show_retention_policies(self, dbname: str):
        if not dbname:
            raise ValueError("empty database name")

        query_string = f"SHOW RETENTION POLICIES ON {dbname}"
        qr = await self.query(Query(database=dbname, command=query_string, retention_policy=''))
        if not qr.results or not qr.results[0].series:
            return []
        return [val for val in qr.results[0].series[0].values if val]

    async def drop_retention_policy(self, dbname, retention_policy: str):
        if not dbname:
            raise ValueError("empty database name")
        if not retention_policy:
            raise ValueError("empty retention policy name")

        query_string = f"DROP RETENTION POLICY {retention_policy} ON {dbname}"
        return await self._query_post(Query(database=dbname, command=query_string, retention_policy=retention_policy))

    async def _show_query_result(self, database, command: str) -> QueryResult:
        if not database:
            raise ValueError("empty database name")
        if not command:
            raise ValueError("empty query command")
        return await self.query(query=Query(database=database, command=command, retention_policy=''))

    async def _show_with_result_any(self, database, command: str) -> List[ValuesResult]:
        values_results = []
        query_results = await self._show_query_result(database, command)
        if len(query_results.results) == 0:
            return values_results
        for res in query_results.results[0].series:
            values_result = ValuesResult(measurement=res.name, values=[])
            for values in res.values:
                for value in values:
                    values_result.values.append(value)
            values_results.append(values_result)
        return values_results

    async def _show_with_result_key_value(self, database, command: str) -> List[ValuesResult]:
        values_results = []
        query_results = await self._show_query_result(database, command)
        if len(query_results.results) == 0:
            return values_results
        for res in query_results.results[0].series:
            values_result = ValuesResult(measurement=res.name, values=[])
            for values in res.values:
                if len(values) < 2:
                    continue
                values_result.values.append(KeyValue(name=values[0], value=values[1]))
            values_results.append(values_result)
        return values_results

    async def create_measurement(self, measurement: Measurement):
        if measurement is None:
            raise ValueError("empty measurement")
        measurement.check()
        command = measurement.to_string()
        return await self._query_post(Query(database=measurement.database, command=command, retention_policy=''))

    async def show_measurements(self, condition: MeasurementCondition) -> List[str]:
        if condition is None:
            raise ValueError("empty measurement condition")
        condition.check()
        command = condition.to_string()
        result = await self.query(Query(database=condition.database, command=command, retention_policy=''))
        if result.error is not None:
            raise HTTPError(f"show_measurements error result, error: {result.error}")
        measurements = []
        if len(result.results) == 0:
            return measurements
        if result.results[0].error is not None:
            raise HTTPError(f"show_measurements error result, error: {result.results[0].error}")
        if len(result.results[0].series) == 0:
            return measurements
        for v in result.results[0].series[0].values:
            if isinstance(v[0], str):
                measurements.append(str(v[0]))
        return measurements

    async def drop_measurement(self, database: str, retention_policy: str, measurement: str):
        if not database:
            raise ValueError("empty database name")
        if not measurement:
            raise ValueError("empty measurement name")
        command = f"DROP MEASUREMENT {measurement}"
        return await self._query_post(Query(database=database, command=command, retention_policy=retention_policy))

    async def show_tag_keys(self, database, command: str) -> List[ValuesResult]:
        return await self._show_with_result_any(database, command)

    async def show_tag_values(self, database, command: str) -> List[ValuesResult]:
        return await self._show_with_result_key_value(database, command)

    async def show_field_keys(self, database, command: str) -> List[ValuesResult]:
        return await self._show_with_result_key_value(database, command)

    async def show_series(self, database, command: str) -> List[str]:
        values_result = await self._show_with_result_any(database, command)
        series = []
        if len(values_result) == 0:
            return series
        for value in values_result[0].values:
            if isinstance(value, str):
                series.append(value)
        return series
