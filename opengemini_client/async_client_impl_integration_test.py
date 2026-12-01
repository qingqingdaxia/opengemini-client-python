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
integration smoke tests of the async client

they run against the openGemini server started by the CI workflow, see
.github/workflows/py_test.yml, so a local openGemini at 127.0.0.1:8086 is required
"""

import asyncio
import datetime
import unittest

from opengemini_client import models, test_utils

POLL_INTERVAL_SECONDS = 0.5
POLL_TIMEOUT_SECONDS = 20


class AsyncIntegrationTest(unittest.IsolatedAsyncioTestCase):

    def _database(self):
        return 'async_it_' + self._testMethodName

    async def _wait_for_series(self, cli, database, measurement):
        """written points are not visible immediately, poll until the series appears"""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + POLL_TIMEOUT_SECONDS
        while loop.time() < deadline:
            result = await cli.query(models.Query(database=database,
                                                  command=f'select * from {measurement}',
                                                  retention_policy=''))
            if result.results and result.results[0].series:
                return result.results[0].series
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
        self.fail(f"data of {measurement} in {database} is not visible after {POLL_TIMEOUT_SECONDS}s")

    @staticmethod
    def _point():
        return models.Point(measurement='m0', precision=models.Precision.PrecisionSecond,
                            fields={'value': 1.5}, tags={'location': 'beijing'},
                            timestamp=datetime.datetime.now())

    async def test_ping(self):
        async with test_utils.get_test_default_async_client() as cli:
            await cli.ping(0)

    async def test_create_and_show_database(self):
        database = self._database()
        async with test_utils.get_test_default_async_client() as cli:
            result = await cli.create_database(database)
            self.assertIsNone(result.error)
            try:
                self.assertIn(database, await cli.show_databases())
            finally:
                await cli.drop_database(database)

    async def test_write_batch_points(self):
        database = self._database()
        async with test_utils.get_test_default_async_client() as cli:
            result = await cli.create_database(database)
            self.assertIsNone(result.error)
            try:
                await cli.write_batch_points(database, models.BatchPoints(points=[self._point()]))
                series = await self._wait_for_series(cli, database, 'm0')
                self.assertNotEqual(len(series[0].values), 0)
            finally:
                await cli.drop_database(database)

    async def test_write_by_grpc(self):
        database = self._database()
        async with test_utils.get_test_default_async_client() as cli:
            result = await cli.create_database(database)
            self.assertIsNone(result.error)
            try:
                await cli.write_by_grpc(database, models.BatchPoints(points=[self._point()]))
                series = await self._wait_for_series(cli, database, 'm0')
                self.assertNotEqual(len(series[0].values), 0)
            finally:
                await cli.drop_database(database)

    async def test_retention_policy(self):
        database = self._database()
        rp = models.RpConfig(name='rp0', duration='2h', shard_group_duration='2h', index_duration='2h')
        async with test_utils.get_test_default_async_client() as cli:
            result = await cli.create_database(database)
            self.assertIsNone(result.error)
            try:
                result = await cli.create_retention_policy(database, rp, True)
                self.assertIsNone(result.error)
                policies = await cli.show_retention_policies(database)
                self.assertIn('rp0', [policy[0] for policy in policies])
                await cli.drop_retention_policy(database, 'rp0')
            finally:
                await cli.drop_database(database)


if __name__ == '__main__':
    unittest.main()
