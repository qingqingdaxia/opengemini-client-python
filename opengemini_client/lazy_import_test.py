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
unit tests of the lazy AsyncClient import, no cluster and no httpx are required
"""
# the imports are done inside the tests on purpose, they exercise the lazy attribute
# pylint: disable=import-outside-toplevel

import unittest
from unittest import mock

import opengemini_client


class LazyImportTest(unittest.TestCase):

    def test_async_client_is_resolved_lazily(self):
        from opengemini_client import AsyncClient

        self.assertEqual(AsyncClient.__name__, 'AsyncOpenGeminiDBClient')
        self.assertIn('AsyncClient', dir(opengemini_client))

    def test_async_client_reports_missing_httpx(self):
        opengemini_client.__dict__.pop('AsyncClient', None)
        with mock.patch('opengemini_client.importlib.import_module',
                        side_effect=ModuleNotFoundError("No module named 'httpx'")):
            with self.assertRaises(ImportError) as ctx:
                # pylint: disable=unused-import
                from opengemini_client import AsyncClient

        self.assertIn('httpx', str(ctx.exception))
        self.assertIn('[async]', str(ctx.exception))

    def test_unknown_attribute_raises_attribute_error(self):
        with self.assertRaises(AttributeError):
            getattr(opengemini_client, 'not_exist')


if __name__ == '__main__':
    unittest.main()
