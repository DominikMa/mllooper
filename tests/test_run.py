import logging

import git
import pytest

from mllooper.run import git_clone_module


@pytest.mark.parametrize("with_commit", [False, True])
def test_git_clone_module(tmp_path, caplog, with_commit):
    source = tmp_path / "example"
    with git.Repo.init(source) as repo:
        expected = repo.index.commit("Initial commit").hexsha if with_commit else "no commit"

    with caplog.at_level(logging.INFO, logger="mllooper.cli"):
        clone_dir, alias = git_clone_module(source.as_uri())

    with clone_dir as path, git.Repo(path) as clone:
        assert alias == "example"
        assert clone.head.is_valid() is with_commit
        assert f"({expected})" in caplog.text
