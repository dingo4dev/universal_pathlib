"""OSS tests run without credentials or network access.

Unlike the S3 and GCS tests there is no local OSS emulator, so only the shared
pure path tests run against ``OSSPath``. Operations on the filesystem are tested
with the real ``ossfs`` backend and mocked network calls.
"""

import io
import subprocess
import sys

import pytest

from upath import UPath
from upath._flavour import WrappedFileSystemFlavour
from upath._flavour_sources import OSSFileSystemFlavour
from upath.implementations.cloud import OSSPath
from upath.registry import get_upath_class

from ..cases import JoinablePathTests
from ..utils import OverrideMeta
from ..utils import extends_base
from ..utils import overrides_base

ENDPOINT = "https://oss.example.com"


class TestUPathOSS(JoinablePathTests, metaclass=OverrideMeta):
    @pytest.fixture(autouse=True)
    def path(self):
        pytest.importorskip("ossfs")
        self.ossso = {"endpoint": ENDPOINT}
        self.path = UPath("oss://test-bucket", **self.ossso)

    @overrides_base
    def test_is_correct_class(self):
        assert isinstance(self.path, OSSPath)
        assert get_upath_class("oss", fallback=False) is OSSPath

    @extends_base
    def test_relative_to_extra(self):
        assert "file.txt" == str(
            UPath("oss://test-bucket/file.txt").relative_to(UPath("oss://test-bucket"))
        )

    @extends_base
    @pytest.mark.parametrize(
        "joiner", [["bucket", "path", "file"], ["bucket/path/file"]]
    )
    def test_no_bucket_joinpath(self, joiner):
        path = UPath("oss://", **self.ossso)
        path = path.joinpath(*joiner)
        assert str(path) == "oss://bucket/path/file"

    @extends_base
    def test_creating_osspath_with_bucket(self):
        path = UPath("oss://", bucket="bucket", **self.ossso)
        assert str(path) == "oss://bucket/"

    @extends_base
    def test_bucket_is_the_drive(self):
        path = UPath("oss://bucket/dir/file.txt", **self.ossso)
        assert path.drive == "bucket"
        assert path.path == "bucket/dir/file.txt"
        assert str(path.parent) == "oss://bucket/dir"
        assert path.parent.storage_options == path.storage_options

    @extends_base
    def test_protocol_keyword_without_scheme(self):
        path = UPath("bucket/dir/file.txt", protocol="oss", **self.ossso)
        assert path == UPath("oss://bucket/dir/file.txt", **self.ossso)


def test_path_with_hash_and_space():
    assert "with#hash and space" in UPath("oss://bucket/with#hash and space/abc").parts


def test_pathlib_consistent_join():
    b0 = UPath("oss://mybucket/withkey/").joinpath("subfolder/myfile.txt")
    b1 = UPath("oss://mybucket/withkey").joinpath("subfolder/myfile.txt")
    assert b0 == b1
    assert "oss://mybucket/withkey/subfolder/myfile.txt" == str(b0) == str(b1)


def test_oss_preserves_empty_key_segments():
    path = UPath("oss://bucket/dir//file.txt")
    assert str(path) == "oss://bucket/dir//file.txt"
    assert path.path == "bucket/dir//file.txt"


@pytest.mark.parametrize(
    "path, expected_drive_tail",
    [
        ("oss://bucket", ("bucket", "")),
        ("oss://bucket/dir//file.txt", ("bucket", "/dir//file.txt")),
    ],
)
def test_oss_generated_flavour_parses_bucket_as_drive(path, expected_drive_tail):
    flavour = WrappedFileSystemFlavour(OSSFileSystemFlavour, netloc_is_anchor=True)
    assert flavour.splitdrive(path) == expected_drive_tail


@pytest.mark.xfail(
    strict=True,
    reason=(
        "candidate bug: ossfs.OSSFileSystem._strip_protocol keeps a leading '/',"
        " so the bucket is lost once fsspec resolved the real filesystem class"
        " before the first oss UPath was created"
    ),
)
@pytest.mark.parametrize("path", ["oss://bucket", "oss://bucket/dir//file.txt"])
def test_oss_real_flavour_parses_bucket_as_drive(path):
    ossfs = pytest.importorskip("ossfs")
    generated = WrappedFileSystemFlavour(OSSFileSystemFlavour, netloc_is_anchor=True)
    real = WrappedFileSystemFlavour(ossfs.OSSFileSystem, netloc_is_anchor=True)
    assert real.splitdrive(path) == generated.splitdrive(path)


@pytest.fixture
def oss_path():
    pytest.importorskip("ossfs")
    return UPath(
        "oss://bucket/dir/file.txt",
        endpoint=ENDPOINT,
        default_block_size=12345,
        skip_instance_cache=True,
    )


def test_oss_storage_options_reach_filesystem(oss_path):
    import ossfs

    fs = oss_path.fs
    assert isinstance(fs, ossfs.OSSFileSystem)
    assert fs._endpoint == ENDPOINT
    assert fs._default_block_size == 12345
    assert oss_path.parent.fs is fs


def test_oss_read_and_write_use_bucket_key_path(oss_path, mocker):
    open_mock = mocker.patch.object(
        oss_path.fs, "_open", return_value=io.BytesIO(b"contents")
    )
    assert oss_path.read_bytes() == b"contents"
    assert open_mock.call_args.args[0] == "bucket/dir/file.txt"
    assert open_mock.call_args.kwargs["mode"] == "rb"

    stream = io.BytesIO()
    write_mock = mocker.spy(stream, "write")
    open_mock.return_value = stream
    assert oss_path.write_bytes(b"new contents") == len(b"new contents")
    write_mock.assert_called_once_with(b"new contents")
    assert open_mock.call_args.args[0] == "bucket/dir/file.txt"
    assert open_mock.call_args.kwargs["mode"] == "wb"


def test_oss_iterdir_lists_bucket_key_path(oss_path, mocker):
    mocker.patch.object(oss_path.fs, "isdir", return_value=True)
    list_mock = mocker.patch.object(
        oss_path.fs,
        "listdir",
        return_value=[{"name": "bucket/dir/file.txt", "type": "file"}],
    )
    assert list(oss_path.parent.iterdir()) == [oss_path]
    list_mock.assert_called_once_with("bucket/dir")


def test_oss_backend_errors_propagate(oss_path, mocker):
    mocker.patch.object(oss_path.fs, "_open", side_effect=PermissionError("denied"))
    with pytest.raises(PermissionError, match="denied"):
        oss_path.read_bytes()


def test_oss_backend_is_optional():
    code = """
import sys
sys.modules["ossfs"] = None
from upath import UPath
path = UPath("oss://bucket/key")
assert str(path) == "oss://bucket/key"
try:
    path.fs
except ImportError as exc:
    assert "ossfs" in str(exc)
else:
    raise AssertionError("missing ossfs did not raise ImportError")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
