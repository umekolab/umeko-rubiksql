"""Owner-scoped text attachments reuse the bounded chunk upload store."""
from __future__ import annotations

from ..catalog.uploads import UploadStore
from ..errors import ValidationError
from ..knowledge.user_rules import OWNER_KEY


def pasted_file_store(settings, owner):
    if not isinstance(owner, str) or not OWNER_KEY.fullmatch(owner):
        raise ValidationError('粘贴文件需要用户身份')
    store = UploadStore(settings)
    store.root = settings.data_dir / 'pasted-attachments' / owner
    return store


def pasted_file_path(settings, owner, identity):
    store = pasted_file_store(settings, owner)
    store.staging(identity)  # Validate the ID before resolving any filesystem path.
    files = store.files(identity, 'documents')
    if len(files) != 1 or files[0].name != 'pasted.txt':
        raise ValidationError('粘贴文件格式不正确')
    return files[0]
