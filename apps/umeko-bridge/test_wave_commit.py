"""Admin confirmations must survive restarts and reject partial writes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest

import knowledge_preview
import knowledge_store
import shared
from scope_admin import AdminError


class PreviewTransaction(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.service = shared.Service(host_managed=True)
        self.service.bridge = SimpleNamespace(mutex=threading.RLock(), root=self.root)
        self.service.bridge.started = threading.Event()
        self.service.bridge.started.set()
        self.service.bridge.failed = False
        self.base = '/admin/scopes/global/knowledge/'
        self.input = self.root / 'rules.json'
        self.items = [dict(title='收入', content='只统计已付款订单')]
        self.input.write_text(json.dumps(self.items), encoding='utf8')

    def request(self, method, endpoint, **body):
        request = SimpleNamespace(method=method, url=SimpleNamespace(path=endpoint),
                                  query_params={}, headers={})
        return self.service.admin_request(self.root, request, body)[0]

    def test_confirm_rollback_reopen_and_owner(self):
        result = self.request('POST', self.base+'convert-preview',
                              kind='rules', **{'path': str(self.input)})
        pid = result['preview_id']
        path = self.base + 'previews/' + pid
        self.addCleanup(knowledge_preview._PREVIEWS.pop, pid, None)
        with self.assertRaises(AdminError):
            self.request('DELETE', path.replace('global', 'abc123abc123'))
        self.assertEqual(self.request('GET', path)['status'], 'ready')
        commit = path + '/commit'
        with self.assertRaises(AdminError):
            self.request('POST', commit, commit_id='one', items=self.items+[{'title': ''}])
        self.assertEqual(knowledge_store.list_rules(self.root, 'global', 'global'), [])
        first = self.request('POST', commit, commit_id='one', items=self.items)
        knowledge_preview._PREVIEWS.pop(pid)
        self.service = shared.Service(host_managed=True)
        self.assertEqual(first, self.request('POST', commit, commit_id='one', items=self.items))
        self.assertIsNone(self.service.bridge)
        self.assertEqual(knowledge_store.get_revision(self.root, 'global', 'global'), 1)
        self.assertEqual(len(knowledge_store.list_rules(self.root, 'global', 'global')), 1)
        with self.assertRaises(AdminError):
            self.request('POST', commit.replace('global','abc123abc123'), commit_id='one', items=self.items)

    def test_unavailable_engine_does_not_commit(self):
        result = self.request("POST", self.base + "convert-preview", kind="rules", path=str(self.input))
        pid = result["preview_id"]
        self.addCleanup(knowledge_preview._PREVIEWS.pop, pid, None)
        self.service.bridge.failed = True
        with self.assertRaisesRegex(RuntimeError, "engine unavailable"):
            self.request("POST", self.base + "previews/" + pid + "/commit", commit_id="blocked")
        self.assertFalse(knowledge_store.list_rules(self.root, "global", "global"))
        self.assertEqual(knowledge_preview.get_preview(pid)["status"], "ready")

    def test_cold_descriptions(self):
        self.service.bridge = None
        self.assertEqual(self.request('GET', '/admin/scopes/global/descriptions')['descriptions'], [])
        self.assertIsNone(self.service.bridge)

    def test_schema_or_engine_change_blocks_confirmation(self):
        row = dict(source_id='orders', ready=True, engine_id='e1',
                   tables=[dict(name='sales', columns=[dict(name='amount', type='INT')])])
        self.service.bridge.state = {'scopes': {'global': {'files': {'orders': row}}}}
        for change in ('engine', 'column'):
            result = self.request('POST', self.base+'convert-preview', kind='rules',
                                  logical_source_id='orders', path=str(self.input))
            pid = result['preview_id']
            self.addCleanup(knowledge_preview._PREVIEWS.pop, pid, None)
            if change == 'engine':
                row['engine_id'] = 'e2'
            else:
                row['tables'][0]['columns'][0]['name'] = 'new_amount'
            with self.assertRaises(AdminError) as caught:
                self.request('POST', self.base+'previews/'+pid+'/commit',
                             commit_id=change, items=self.items)
            self.assertEqual(caught.exception.payload['error_code'], 'schema_changed')
        self.assertEqual(knowledge_store.list_rules(self.root, 'global', 'global'), [])

