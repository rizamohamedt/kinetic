FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2 \
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ libosmesa6 libgl1 libglib2.0-0 libglfw3 libegl1 libgomp1 && \
    rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 studio
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
RUN mkdir -p /home/studio/app && chown studio:studio /home/studio/app
USER studio
WORKDIR /home/studio/app
ADD --chown=studio:studio source.tar.gz ./
RUN python benchmark/build.py && python predictor/rapid.py && python predictor/handheld.py && python make_demo.py
EXPOSE 7860
CMD ["python", "hosted.py"]
