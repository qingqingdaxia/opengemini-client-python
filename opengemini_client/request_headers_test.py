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
unit tests of the request header builder shared by the http based clients
"""

import unittest

from opengemini_client.models import Address, AuthConfig, AuthType, Config
from opengemini_client.request_headers import build_request_headers


def _config(**kwargs):
    config = Config(address=[Address(host='127.0.0.1', port=8086)])
    for name, value in kwargs.items():
        setattr(config, name, value)
    return config


def _password_auth():
    return AuthConfig(auth_type=AuthType.PASSWORD, username='u', password='p')


class BuildRequestHeadersTest(unittest.TestCase):

    def test_password_auth_header(self):
        headers = build_request_headers(_config(auth_config=_password_auth()), 'GET', '/query')

        self.assertEqual(headers['Authorization'], 'Basic dTpw')

    def test_no_auth_required_path(self):
        headers = build_request_headers(_config(auth_config=_password_auth()), 'GET', '/ping')

        self.assertNotIn('Authorization', headers)

    def test_method_is_case_insensitive(self):
        headers = build_request_headers(_config(auth_config=_password_auth()), 'get', '/ping')

        self.assertNotIn('Authorization', headers)

    def test_gzip_get_has_no_content_encoding(self):
        headers = build_request_headers(_config(gzip_enabled=True), 'GET', '/query')

        self.assertEqual(headers['Accept-Encoding'], 'gzip')
        self.assertNotIn('Content-Encoding', headers)

    def test_gzip_without_auth_keeps_gzip_headers(self):
        headers = build_request_headers(_config(gzip_enabled=True), 'POST', '/write', body_present=True)

        self.assertEqual(headers['Content-Encoding'], 'gzip')

    def test_caller_headers_are_not_mutated(self):
        caller_headers = {'X-Trace': '1'}

        headers = build_request_headers(_config(gzip_enabled=True, auth_config=_password_auth()),
                                        'GET', '/query', caller_headers)

        self.assertEqual(caller_headers, {'X-Trace': '1'})
        self.assertEqual(headers['X-Trace'], '1')

    def test_token_auth_is_not_supported(self):
        auth_config = AuthConfig(auth_type=AuthType.TOKEN, token='secret')

        with self.assertRaises(ValueError):
            build_request_headers(_config(auth_config=auth_config), 'GET', '/query')


if __name__ == '__main__':
    unittest.main()
