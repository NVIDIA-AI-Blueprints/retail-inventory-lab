"""Read-only filesystem backend for isolated Inventory Agent graphs."""

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import EditResult, FileUploadResponse, WriteResult


class ReadOnlyFilesystemBackend(FilesystemBackend):
    """Filesystem backend that permits reads and searches while denying writes."""

    def write(self, file_path: str, content: str) -> WriteResult:
        """Deny writes to a read-only filesystem route."""
        return WriteResult(error="permission_denied", path=file_path)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        """Deny edits to a read-only filesystem route."""
        return EditResult(error="permission_denied", path=file_path, occurrences=None)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Deny uploads to a read-only filesystem route."""
        return [FileUploadResponse(path=file_path, error="permission_denied") for file_path, _content in files]
