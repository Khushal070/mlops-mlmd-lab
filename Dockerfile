# TFX 1.15 needs Python 3.9-3.10 and Linux/macOS wheels, so the lab runs in this image on any host.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    LAB_PIPELINE_ROOT=/work/pipeline

# C/C++ compiler: pyfarmhash (an apache-beam dependency) has no prebuilt wheel and is compiled.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /lab

# Layer 1: the TFX stack from exact pins, then frozen. Docker caches this layer, so later
# changes to the tools below do not reinstall TFX.
# wheel: the Trainer packages trainer/shoppers_trainer.py into a wheel before running it.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip setuptools wheel \
 && pip install -r /tmp/requirements.txt \
 && pip freeze > /tmp/tfx-constraints.txt

# Layer 2: notebook and test tools, with every TFX dependency held at its frozen version.
# setuptools<70: apache-beam 2.47 imports pkg_resources, which newer setuptools no longer ships.
COPY requirements-tools.txt /tmp/requirements-tools.txt
RUN pip install "setuptools<70" \
 && pip install -c /tmp/tfx-constraints.txt -r /tmp/requirements-tools.txt

EXPOSE 8888
# The repo is mounted at /lab at run time (see README), so nothing else is copied in.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--ServerApp.token=", "--ServerApp.root_dir=/lab"]
