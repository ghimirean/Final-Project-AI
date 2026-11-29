"""Guards for the web deployment files (Dockerfile, .dockerignore, the Space
header in README.md). The image itself is built and started by
.github/workflows/docker.yml; these checks run in every normal test run.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def test_dockerfile_is_the_web_app_on_port_7860():
    d = read("Dockerfile")
    assert d.startswith("#") and "FROM python:3.11-slim" in d
    assert re.search(r"apt-get install[^\n]*\bffmpeg\b", d)
    assert "download.pytorch.org/whl/cpu" in d                       # CPU-only torch
    assert "INTERVAI_WEB=1" in d and "useradd -m -u 1000 user" in d
    assert "scripts/download_models.py" in d                         # models baked in at build time
    assert '"--server.port=7860"' in d and '"--server.headless=true"' in d and '"dashboard.py"' in d


def test_no_keys_or_personal_files_in_the_image():
    # no Dockerfile instruction (ENV, ARG, RUN ...) may set a key; comments may show usage
    instructions = [line for line in read("Dockerfile").splitlines() if not line.lstrip().startswith("#")]
    assert not any(re.search(r"(?i)(GROQ|RAPIDAPI|GEMINI)_API_KEY", line) for line in instructions)
    ignore = read(".dockerignore").splitlines()
    for pattern in (".env", "output/", "recordings/", "data/*.pdf", "data/*.docx", "CLAUDE.md"):
        assert pattern in ignore


def test_space_header_in_readme():
    header = read("README.md").split("---")[1]
    assert re.search(r"^sdk: docker$", header, re.M) and re.search(r"^app_port: 7860$", header, re.M)
    description = re.search(r"^short_description: (.+)$", header, re.M).group(1)
    assert len(description) <= 60                                    # the Hub's limit


def test_the_files_the_web_demo_needs_are_in_git():
    for path in ("data/demo_jobs.json", "tests/fixtures/resume_numeric_dates.docx",
                 "models/resume_ner/meta.json", "scripts/download_models.py"):
        assert os.path.isfile(os.path.join(ROOT, path)), path


def test_space_files_match_the_repo_image():
    space, repo = read("deploy/huggingface/Dockerfile"), read("Dockerfile")
    cmd = lambda d: d[d.index("CMD"):]                                  # noqa: E731
    assert cmd(space) == cmd(repo)                                      # same app, same flags
    assert "git clone" in space and "INTERVAI_REF=main" in space
    for needed in ("ffmpeg", "libgl1", "INTERVAI_WEB=1", "download.pytorch.org/whl/cpu",
                   "scripts/download_models.py", "useradd -m -u 1000 user"):
        assert needed in space, needed
    header = lambda text: text.split("---")[1]                         # noqa: E731
    assert header(read("deploy/huggingface/README.md")) == header(read("README.md"))
