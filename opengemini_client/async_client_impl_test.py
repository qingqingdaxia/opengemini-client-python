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
unit tests of the async client, a mocked transport is used so no cluster is required
"""
# the tests inspect the private tls / grpc state of the client on purpose
# pylint: disable=protected-access

import asyncio
import gzip
import os
import ssl
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from unittest import mock

import httpx
from requests import HTTPError

from opengemini_client import grpc_client, models
from opengemini_client.async_client_impl import AsyncOpenGeminiDBClient
from opengemini_client.measurement import FieldType, Measurement, MeasurementCondition

QUERY_RESULT = {
    "results": [
        {
            "statement_id": 0,
            "series": [
                {
                    "name": "m0",
                    "columns": ["time", "value"],
                    "values": [["2024-01-01T00:00:00Z", 1.5]],
                }
            ],
        }
    ]
}


def _new_client(handler, **kwargs):
    config_kwargs = {
        'address': [models.Address(host='127.0.0.1', port=8086)],
        'timeout': timedelta(seconds=30),
        'connection_timeout': timedelta(seconds=10),
        'grpc_config': models.GrpcConfig(address=[models.Address(host='127.0.0.1', port=8305)]),
    }
    config_kwargs.update(kwargs)
    return AsyncOpenGeminiDBClient(models.Config(**config_kwargs), transport=httpx.MockTransport(handler))


def _recording_handler(response=None):
    """record every request and always answer with the given response"""
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if response is None:
            return httpx.Response(200, json=QUERY_RESULT)
        return response

    return requests, handler


class AsyncQueryTest(unittest.IsolatedAsyncioTestCase):

    async def test_query_success(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=QUERY_RESULT)

        async with _new_client(handler) as cli:
            qr = await cli.query(models.Query(database='db0', command='select * from m0',
                                              retention_policy='rp0'))

        self.assertIsNone(qr.error)
        self.assertEqual(len(qr.results), 1)
        self.assertEqual(qr.results[0].series[0].name, 'm0')
        self.assertEqual(qr.results[0].series[0].values, [['2024-01-01T00:00:00Z', 1.5]])

        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertEqual(request.method, 'GET')
        self.assertEqual(request.url.path, '/query')
        self.assertEqual(request.url.params['db'], 'db0')
        self.assertEqual(request.url.params['q'], 'select * from m0')
        self.assertEqual(request.url.params['rp'], 'rp0')
        # the default precision is nanoseconds, same as the sync client
        self.assertEqual(request.url.params['epoch'], 'ns')

    async def test_query_with_precision(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=QUERY_RESULT)

        async with _new_client(handler) as cli:
            await cli.query(models.Query(database='db0', command='select * from m0',
                                         retention_policy='rp0',
                                         precision=models.Precision.PrecisionSecond))

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].url.params['epoch'], 's')

    async def test_query_http_error(self):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, text='error parsing query')

        async with _new_client(handler) as cli:
            with self.assertRaises(HTTPError) as ctx:
                await cli.query(models.Query(database='db0', command='bad sql', retention_policy=''))
        self.assertIn('400', str(ctx.exception))
        self.assertIn('error parsing query', str(ctx.exception))

    async def test_query_result_error(self):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"results": [{"error": "database not found"}]})

        async with _new_client(handler) as cli:
            qr = await cli.query(models.Query(database='nope', command='show measurements',
                                              retention_policy=''))
        self.assertEqual(qr.results[0].error, 'database not found')

    async def test_write_gzip(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured['headers'] = request.headers
            captured['body'] = request.content
            return httpx.Response(204)

        point = models.Point(measurement='m0', precision=models.Precision.PrecisionSecond,
                             fields={'x': 1.0}, tags={'a': 'ax'},
                             timestamp=datetime.now())
        async with _new_client(handler, gzip_enabled=True) as cli:
            await cli.write_batch_points('db0', models.BatchPoints(points=[point]))

        self.assertEqual(captured['headers']['content-encoding'], 'gzip')
        self.assertEqual(captured['headers']['accept-encoding'], 'gzip')
        self.assertIn(b'm0,a=ax x=1.0', gzip.decompress(captured['body']))

    async def test_basic_auth_header(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured[request.url.path] = request.headers.get('authorization')
            if request.url.path == '/ping':
                return httpx.Response(204)
            return httpx.Response(200, json=QUERY_RESULT)

        auth = models.AuthConfig(auth_type=models.AuthType.PASSWORD, username='u', password='p')
        async with _new_client(handler, auth_config=auth) as cli:
            await cli.query(models.Query(database='db0', command='show databases', retention_policy=''))
            await cli.ping(0)

        self.assertTrue(captured['/query'].startswith('Basic '))
        self.assertIsNone(captured['/ping'])

    async def test_ping_failure(self):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text='')

        async with _new_client(handler) as cli:
            with self.assertRaises(HTTPError):
                await cli.ping(0)

    async def test_ping_success(self):
        requests, handler = _recording_handler(httpx.Response(204))
        async with _new_client(handler) as cli:
            await cli.ping(0)

        self.assertEqual(requests[0].method, 'GET')
        self.assertEqual(requests[0].url.path, '/ping')

    async def test_endpoint_round_robin(self):
        hosts = []

        def handler(request: httpx.Request) -> httpx.Response:
            hosts.append(request.url.host)
            return httpx.Response(200, json=QUERY_RESULT)

        cfg = models.Config(address=[models.Address(host='4.4.4.4', port=8086),
                                     models.Address(host='5.5.5.5', port=8086)])
        async with AsyncOpenGeminiDBClient(cfg, transport=httpx.MockTransport(handler)) as cli:
            for _ in range(4):
                await cli.query(models.Query(database='db0', command='show databases', retention_policy=''))

        self.assertEqual(hosts, ['4.4.4.4', '5.5.5.5', '4.4.4.4', '5.5.5.5'])

    async def test_concurrent_queries_do_not_block_each_other(self):
        async def handler(_request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.2)
            return httpx.Response(200, json=QUERY_RESULT)

        async with _new_client(handler) as cli:
            started = time.monotonic()
            await asyncio.gather(*[
                cli.query(models.Query(database='db0', command='show databases', retention_policy=''))
                for _ in range(10)
            ])
            elapsed = time.monotonic() - started

        # 10 x 200ms sequentially would need ~2s, concurrently it should be close to 200ms
        self.assertLess(elapsed, 1.0)

    async def test_index_out_of_range(self):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(204)

        async with _new_client(handler) as cli:
            with self.assertRaises(ValueError):
                await cli.ping(3)

    async def test_default_transport_construction(self):
        cfg = models.Config(address=[models.Address(host='127.0.0.1', port=8086)])
        async with AsyncOpenGeminiDBClient(cfg):
            pass


class AsyncTlsTest(unittest.IsolatedAsyncioTestCase):

    async def test_http_scheme_when_tls_disabled(self):
        schemes = []

        def handler(request: httpx.Request) -> httpx.Response:
            schemes.append(request.url.scheme)
            return httpx.Response(200, json=QUERY_RESULT)

        async with _new_client(handler) as cli:
            await cli.query(models.Query(database='db0', command='show databases', retention_policy=''))

        self.assertEqual(schemes, ['http'])

    async def test_https_scheme_when_tls_enabled(self):
        schemes = []

        def handler(request: httpx.Request) -> httpx.Response:
            schemes.append(request.url.scheme)
            return httpx.Response(200, json=QUERY_RESULT)

        async with _new_client(handler, tls_enabled=True) as cli:
            await cli.query(models.Query(database='db0', command='show databases', retention_policy=''))

        self.assertEqual(schemes, ['https'])

    def test_verify_defaults_to_true(self):
        self.assertIs(AsyncOpenGeminiDBClient._build_tls_verify(None), True)
        self.assertIs(AsyncOpenGeminiDBClient._build_tls_verify(models.TlsConfig()), True)

    def test_ca_and_client_cert_share_one_context(self):
        fake_context = mock.MagicMock()
        with mock.patch('opengemini_client.async_client_impl.ssl.create_default_context',
                        return_value=fake_context) as create_context:
            result = AsyncOpenGeminiDBClient._build_tls_verify(
                models.TlsConfig(ca_file='ca.crt', cert_file='client.crt', key_file='client.key'))

        create_context.assert_called_once_with(cafile='ca.crt')
        fake_context.load_cert_chain.assert_called_once_with(certfile='client.crt', keyfile='client.key')
        self.assertIs(result, fake_context)

    def test_cert_key_can_be_a_single_pem_file(self):
        fake_context = mock.MagicMock()
        with mock.patch('opengemini_client.async_client_impl.ssl.create_default_context',
                        return_value=fake_context):
            AsyncOpenGeminiDBClient._build_tls_verify(models.TlsConfig(cert_file='client.pem'))

        fake_context.load_cert_chain.assert_called_once_with(certfile='client.pem', keyfile=None)

    def test_insecure_skip_verify(self):
        context = AsyncOpenGeminiDBClient._build_tls_verify(models.TlsConfig(insecure_skip_verify=True))

        self.assertIsInstance(context, ssl.SSLContext)
        self.assertFalse(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_NONE)

    def test_async_client_does_not_pass_deprecated_cert(self):
        cfg = models.Config(address=[models.Address(host='127.0.0.1', port=8443)],
                            tls_enabled=True,
                            tls_config=models.TlsConfig(ca_file='ca.crt'))
        with mock.patch('opengemini_client.async_client_impl.httpx.AsyncClient') as async_client, \
                mock.patch('opengemini_client.async_client_impl.ssl.create_default_context'):
            AsyncOpenGeminiDBClient(cfg)

        client_options = async_client.call_args.kwargs
        self.assertNotIn('cert', client_options)
        self.assertIn('verify', client_options)

    def test_async_client_uses_insecure_context(self):
        cfg = models.Config(address=[models.Address(host='127.0.0.1', port=8443)],
                            tls_enabled=True,
                            tls_config=models.TlsConfig(insecure_skip_verify=True))
        with mock.patch('opengemini_client.async_client_impl.httpx.AsyncClient') as async_client:
            AsyncOpenGeminiDBClient(cfg)

        verify = async_client.call_args.kwargs['verify']
        self.assertIsInstance(verify, ssl.SSLContext)
        self.assertEqual(verify.verify_mode, ssl.CERT_NONE)


def _fake_channel():
    channel = mock.MagicMock()
    channel.close = mock.AsyncMock()
    return channel


class AsyncGrpcWriteTest(unittest.IsolatedAsyncioTestCase):

    @staticmethod
    def _grpc_config(**kwargs):
        config_kwargs = {'address': [models.Address(host='127.0.0.1', port=8305)]}
        config_kwargs.update(kwargs)
        return models.GrpcConfig(**config_kwargs)

    async def test_write_by_grpc_requires_grpc_config(self):
        async with _new_client(lambda _request: httpx.Response(204), grpc_config=None) as cli:
            with self.assertRaises(ValueError):
                await cli.write_by_grpc('db0', models.BatchPoints(points=[]))

    async def test_write_by_grpc_reuses_one_channel(self):
        calls = []

        async def fake_write(**kwargs):
            calls.append(kwargs)

        channel = _fake_channel()
        with mock.patch('opengemini_client.async_client_impl.grpc_client.write_async',
                        side_effect=fake_write), \
                mock.patch('opengemini_client.async_client_impl.grpc.aio.insecure_channel',
                           return_value=channel) as insecure_channel:
            async with _new_client(lambda _request: httpx.Response(204)) as cli:
                await cli.write_by_grpc('db0', models.BatchPoints(points=[]))
                await cli.write_by_grpc('db1', models.BatchPoints(points=[]))

        insecure_channel.assert_called_once_with('127.0.0.1:8305')
        # the channel is closed by close(), not by every write
        channel.close.assert_awaited_once()
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]['timeout'], 30.0)

    async def test_write_by_grpc_passes_grpc_auth(self):
        calls = []

        async def fake_write(**kwargs):
            calls.append(kwargs)

        auth_config = models.AuthConfig(auth_type=models.AuthType.PASSWORD, username='user', password='pwd')
        grpc_config = self._grpc_config(auth_config=auth_config)
        with mock.patch('opengemini_client.async_client_impl.grpc_client.write_async', side_effect=fake_write), \
                mock.patch('opengemini_client.async_client_impl.grpc.aio.insecure_channel',
                           return_value=_fake_channel()):
            async with _new_client(lambda _request: httpx.Response(204), grpc_config=grpc_config) as cli:
                await cli.write_by_grpc('db0', models.BatchPoints(points=[]))

        self.assertEqual(calls[0]['username'], 'user')
        self.assertEqual(calls[0]['password'], 'pwd')

    async def test_no_grpc_credentials_without_tls(self):
        async with _new_client(lambda _request: httpx.Response(204)) as cli:
            self.assertIsNone(cli._grpc_credentials)

    async def test_grpc_tls_credentials_are_loaded_at_init(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ca_file = os.path.join(tmp_dir, 'ca.pem')
            with open(ca_file, 'wb') as fd:
                fd.write(b'ca')
            grpc_config = self._grpc_config(tls_enable=True, tls_config=models.TlsConfig(ca_file=ca_file))
            async with _new_client(lambda _request: httpx.Response(204), grpc_config=grpc_config) as cli:
                self.assertIsNotNone(cli._grpc_credentials)
                # the channel is created on the first write, not at init
                self.assertEqual(cli._grpc_channels, {})

    async def test_grpc_tls_missing_file_fails_fast(self):
        grpc_config = self._grpc_config(tls_enable=True,
                                        tls_config=models.TlsConfig(ca_file='/nonexistent/ca.pem'))
        with self.assertRaises(ValueError):
            _new_client(lambda _request: httpx.Response(204), grpc_config=grpc_config)

    async def test_write_by_grpc_uses_secure_channel_with_tls(self):
        channel = _fake_channel()
        with tempfile.TemporaryDirectory() as tmp_dir:
            ca_file = os.path.join(tmp_dir, 'ca.pem')
            with open(ca_file, 'wb') as fd:
                fd.write(b'ca')
            grpc_config = self._grpc_config(tls_enable=True, tls_config=models.TlsConfig(ca_file=ca_file))
            with mock.patch('opengemini_client.async_client_impl.grpc_client.write_async',
                            new=mock.AsyncMock()), \
                    mock.patch('opengemini_client.async_client_impl.grpc.aio.secure_channel',
                               return_value=channel) as secure_channel, \
                    mock.patch('opengemini_client.async_client_impl.grpc.aio.insecure_channel') as insecure_channel:
                async with _new_client(lambda _request: httpx.Response(204), grpc_config=grpc_config) as cli:
                    await cli.write_by_grpc('db0', models.BatchPoints(points=[]))
                    credentials = cli._grpc_credentials

        insecure_channel.assert_not_called()
        self.assertEqual(secure_channel.call_args.kwargs['target'], '127.0.0.1:8305')
        self.assertIs(secure_channel.call_args.kwargs['credentials'], credentials)


class GrpcClientAsyncTest(unittest.IsolatedAsyncioTestCase):

    async def test_write_async_passes_timeout_to_stub(self):
        stub = mock.MagicMock()
        stub.Write = mock.AsyncMock(return_value=mock.MagicMock(code=0))
        with mock.patch('opengemini_client.grpc_client.write_pb2_grpc.WriteServiceStub',
                        return_value=stub):
            await grpc_client.write_async(mock.MagicMock(), 'db0', models.BatchPoints(points=[]))
            self.assertIsNone(stub.Write.await_args.kwargs['timeout'])

            await grpc_client.write_async(mock.MagicMock(), 'db0', models.BatchPoints(points=[]),
                                          timeout=30.0)
            self.assertEqual(stub.Write.await_args.kwargs['timeout'], 30.0)


class AsyncDdlTest(unittest.IsolatedAsyncioTestCase):

    async def test_create_database(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            await cli.create_database('db0')

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].method, 'POST')
        self.assertEqual(requests[0].url.path, '/query')
        self.assertEqual(requests[0].url.params['db'], 'db0')
        self.assertEqual(requests[0].url.params['q'], 'CREATE DATABASE db0')

    async def test_create_database_with_retention_policy(self):
        rp = models.RpConfig(name='rp0', duration='7d', shard_group_duration='1d', index_duration='1h')
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            await cli.create_database('db0', rp)

        self.assertEqual(requests[0].url.params['q'],
                         'CREATE DATABASE db0 WITH DURATION 7d REPLICATION 1 '
                         'SHARD DURATION 1d INDEX DURATION 1h NAME rp0')

    async def test_create_database_requires_name(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            with self.assertRaises(ValueError):
                await cli.create_database('')

        self.assertEqual(requests, [])

    async def test_drop_database(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            await cli.drop_database('db0')

        self.assertEqual(requests[0].url.params['q'], 'DROP DATABASE db0')

    async def test_drop_database_requires_name(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            with self.assertRaises(ValueError):
                await cli.drop_database('')

        self.assertEqual(requests, [])

    async def test_create_retention_policy(self):
        rp = models.RpConfig(name='rp0', duration='7d', shard_group_duration='1d', index_duration='1h')
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            await cli.create_retention_policy('db0', rp, True)

        self.assertEqual(requests[0].url.params['q'],
                         'CREATE RETENTION POLICY rp0 ON db0 DURATION 7d REPLICATION 1 '
                         'SHARD DURATION 1d INDEX DURATION 1h DEFAULT')

    async def test_create_retention_policy_validates_arguments(self):
        rp = models.RpConfig(name='rp0', duration='7d', shard_group_duration='1d', index_duration='1h')
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            with self.assertRaises(ValueError):
                await cli.create_retention_policy('', rp, True)
            with self.assertRaises(ValueError):
                await cli.create_retention_policy('db0', None, True)

        self.assertEqual(requests, [])

    async def test_show_retention_policies(self):
        requests, handler = _recording_handler(httpx.Response(200, json={
            'results': [{'series': [{'name': 'retention policies', 'columns': ['name', 'duration'],
                                     'values': [['rp0', '7d'], ['rp1', '30d']]}]}]}))
        async with _new_client(handler) as cli:
            policies = await cli.show_retention_policies('db0')

        self.assertEqual(policies, [['rp0', '7d'], ['rp1', '30d']])
        self.assertEqual(requests[0].url.params['q'], 'SHOW RETENTION POLICIES ON db0')

    async def test_show_retention_policies_requires_db(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            with self.assertRaises(ValueError):
                await cli.show_retention_policies('')

        self.assertEqual(requests, [])

    async def test_drop_retention_policy(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            await cli.drop_retention_policy('db0', 'rp0')

        self.assertEqual(requests[0].url.params['q'], 'DROP RETENTION POLICY rp0 ON db0')
        self.assertEqual(requests[0].url.params['rp'], 'rp0')

    async def test_create_measurement(self):
        measurement = Measurement(database='db0', measurement='m0', retention_policy='',
                                  tags=['location'], fields={'value': FieldType.FieldTypeFloat64})
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            await cli.create_measurement(measurement)

        self.assertEqual(requests[0].url.params['q'],
                         'CREATE MEASUREMENT m0 (location TAG,value FLOAT64 FIELD)')

    async def test_create_measurement_requires_measurement(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            with self.assertRaises(ValueError):
                await cli.create_measurement(None)

        self.assertEqual(requests, [])

    async def test_drop_measurement(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            await cli.drop_measurement('db0', 'rp0', 'm0')

        self.assertEqual(requests[0].url.params['q'], 'DROP MEASUREMENT m0')
        self.assertEqual(requests[0].url.params['rp'], 'rp0')

    async def test_show_measurements(self):
        requests, handler = _recording_handler(httpx.Response(200, json={
            'results': [{'series': [{'name': 'measurements', 'columns': ['name'],
                                     'values': [['m0'], ['m1']]}]}]}))
        async with _new_client(handler) as cli:
            measurements = await cli.show_measurements(MeasurementCondition(database='db0'))

        self.assertEqual(measurements, ['m0', 'm1'])
        self.assertEqual(requests[0].url.params['q'], 'SHOW MEASUREMENTS')

    async def test_show_measurements_raises_on_result_error(self):
        _, handler = _recording_handler(httpx.Response(
            200, json={'results': [{'error': 'database not found'}]}))
        async with _new_client(handler) as cli:
            with self.assertRaises(HTTPError) as ctx:
                await cli.show_measurements(MeasurementCondition(database='db0'))

        self.assertIn('database not found', str(ctx.exception))

    async def test_show_measurements_empty_results(self):
        _, handler = _recording_handler(httpx.Response(200, json={'results': []}))
        async with _new_client(handler) as cli:
            self.assertEqual(await cli.show_measurements(MeasurementCondition(database='db0')), [])

    async def test_show_measurements_empty_series(self):
        _, handler = _recording_handler(httpx.Response(200, json={'results': [{'series': []}]}))
        async with _new_client(handler) as cli:
            self.assertEqual(await cli.show_measurements(MeasurementCondition(database='db0')), [])

    async def test_show_measurements_validates_condition(self):
        requests, handler = _recording_handler()
        async with _new_client(handler) as cli:
            with self.assertRaises(ValueError):
                await cli.show_measurements(None)
            with self.assertRaises(ValueError):
                await cli.show_measurements(MeasurementCondition(database=''))

        self.assertEqual(requests, [])


class AsyncMetadataTest(unittest.IsolatedAsyncioTestCase):

    async def test_show_databases(self):
        requests, handler = _recording_handler(httpx.Response(200, json={
            'results': [{'series': [{'name': 'databases', 'columns': ['name'],
                                     'values': [['db0'], ['db1']]}]}]}))
        async with _new_client(handler) as cli:
            databases = await cli.show_databases()

        self.assertEqual(databases, ['db0', 'db1'])
        self.assertEqual(requests[0].url.path, '/query')
        self.assertEqual(requests[0].url.params['q'], 'SHOW DATABASES')

    async def test_show_databases_empty(self):
        _, handler = _recording_handler(httpx.Response(200, json={'results': []}))
        async with _new_client(handler) as cli:
            self.assertEqual(await cli.show_databases(), [])

    async def test_show_tag_keys(self):
        requests, handler = _recording_handler(httpx.Response(200, json={
            'results': [{'series': [{'name': 'm0', 'columns': ['name'],
                                     'values': [['location'], ['host']]}]}]}))
        async with _new_client(handler) as cli:
            values_results = await cli.show_tag_keys('db0', 'show tag keys from m0')

        self.assertEqual(values_results[0].measurement, 'm0')
        self.assertEqual(values_results[0].values, ['location', 'host'])
        self.assertEqual(requests[0].url.params['q'], 'show tag keys from m0')

    async def test_show_tag_values(self):
        _, handler = _recording_handler(httpx.Response(200, json={
            'results': [{'series': [{'name': 'm0', 'columns': ['key', 'value'],
                                     'values': [['location', 'beijing'], ['host', 'server1']]}]}]}))
        async with _new_client(handler) as cli:
            values_results = await cli.show_tag_values('db0', 'show tag values from m0 with key=location')

        self.assertEqual(values_results[0].measurement, 'm0')
        self.assertEqual(values_results[0].values[0].name, 'location')
        self.assertEqual(values_results[0].values[0].value, 'beijing')

    async def test_show_field_keys(self):
        _, handler = _recording_handler(httpx.Response(200, json={
            'results': [{'series': [{'name': 'm0', 'columns': ['fieldKey', 'fieldType'],
                                     'values': [['value', 'float']]}]}]}))
        async with _new_client(handler) as cli:
            values_results = await cli.show_field_keys('db0', 'show field keys from m0')

        self.assertEqual(values_results[0].values[0].name, 'value')
        self.assertEqual(values_results[0].values[0].value, 'float')

    async def test_show_series(self):
        _, handler = _recording_handler(httpx.Response(200, json={
            'results': [{'series': [{'name': 'series', 'columns': ['key'],
                                     'values': [['m0'], ['m1']]}]}]}))
        async with _new_client(handler) as cli:
            series = await cli.show_series('db0', 'show series from m0')

        self.assertEqual(series, ['m0', 'm1'])

    async def test_show_tag_keys_empty(self):
        _, handler = _recording_handler(httpx.Response(200, json={'results': []}))
        async with _new_client(handler) as cli:
            self.assertEqual(await cli.show_tag_keys('db0', 'show tag keys from m0'), [])


class AsyncWriteTest(unittest.IsolatedAsyncioTestCase):

    async def test_write_batch_points_without_gzip(self):
        point = models.Point(measurement='m0', precision=models.Precision.PrecisionSecond,
                             fields={'x': 1.0}, tags={'a': 'ax'}, timestamp=datetime.now())
        requests, handler = _recording_handler(httpx.Response(204))
        async with _new_client(handler) as cli:
            await cli.write_batch_points('db0', models.BatchPoints(points=[point]))
            await cli.write_batch_points('db0', models.BatchPoints(points=[point]), rp='rp0')

        self.assertEqual(len(requests), 2)
        first = requests[0]
        self.assertEqual(first.method, 'POST')
        self.assertEqual(first.url.path, '/write')
        self.assertEqual(first.url.params['db'], 'db0')
        self.assertEqual(first.url.params['rp'], '')
        self.assertNotIn('content-encoding', first.headers)
        self.assertIn(b'm0,a=ax x=1.0', first.content)
        self.assertEqual(requests[1].url.params['rp'], 'rp0')

    async def test_write_batch_points_http_error(self):
        _, handler = _recording_handler(httpx.Response(400, text='database not found'))
        async with _new_client(handler) as cli:
            with self.assertRaises(HTTPError) as ctx:
                await cli.write_batch_points('nope', models.BatchPoints(points=[]))

        self.assertIn('400', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
