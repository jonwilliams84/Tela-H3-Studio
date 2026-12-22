"""Run with: python -m unittest discover -s tests -p 'test_*.py'."""
import ast
import json
from pathlib import Path
import re
import unittest
from studio.i18n import message, request_language
from tests._source_helpers import iter_studio_py_files

ROOT = Path(__file__).resolve().parents[1]


class LocalizationTests(unittest.TestCase):
    def test_native_dialog_locale_and_fallback(self):
        # English-only build: request_language pins every caller to English, whatever it sends.
        for value in ('en', 'en-US,en;q=0.9', 'EN-gb', 'zh-TW', 'zh-Hant', 'zh-Hant-HK,zh-TW;q=0.9',
                      'ZH_HANT', '', 'zh-CN', 'de', '../../invalid'):
            self.assertEqual(request_language(value), 'en')
        # The dictionaries stay shipped so the translations remain assertable and parity-checked.
        self.assertEqual(message('请选择文件夹', 'en'), 'Choose a folder')
        self.assertEqual(message('请选择文件夹', 'zh-TW'), '請選擇資料夾')
        self.assertEqual(message('请选择文件夹'), 'Choose a folder')
        self.assertEqual(message('action.close', 'invalid'), 'Close')

    def test_locale_key_parity_across_all_dictionaries(self):
        cn = json.loads((ROOT / 'studio/static/locales/zh-CN.json').read_text(encoding='utf-8'))
        tw = json.loads((ROOT / 'studio/static/locales/zh-TW.json').read_text(encoding='utf-8'))
        en = json.loads((ROOT / 'studio/static/locales/en.json').read_text(encoding='utf-8'))
        self.assertEqual(sorted(tw.keys()), sorted(cn.keys()))
        self.assertTrue(set(cn.keys()).issubset(set(en.keys())))

    def test_all_backend_message_phrases_have_english_entries(self):
        en = json.loads((ROOT / 'studio/static/locales/en.json').read_text(encoding='utf-8'))
        for fp in iter_studio_py_files(ROOT):
            rel = fp.relative_to(ROOT).as_posix()
            tree = ast.parse(fp.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for phrase in re.findall(r'[\u3400-\u9fff]+', node.value):
                        self.assertIn(phrase, en, f'{rel}:{node.lineno}: {phrase}')

    def test_native_folder_dialog_uses_selected_locale(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from studio.app import api_pick_folder
        # English-only build: the native dialog is English whatever accept-language the client sends.
        for locale in ('en', 'zh-TW', 'zh-CN'):
            with patch('studio.app.subprocess.run', return_value=SimpleNamespace(stdout='')) as run:
                with patch('studio.app.os.name', 'nt'):
                    api_pick_folder(SimpleNamespace(headers={'accept-language': locale}))
                self.assertIn('Choose a folder', run.call_args.args[0][-1])


if __name__ == '__main__':
    unittest.main()
