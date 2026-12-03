FROM python@sha256:da047cb8f9d1d98e5c070f5300ba9f7274e33b8fc0e5be5ed88740aed1b95ba9
WORKDIR /opt/drawpath
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DRAWPATH_HOST=0.0.0.0 DRAWPATH_DATA=/workbench
COPY requirements.lock .
COPY .wheelhouse /opt/wheels
RUN pip install --no-index --find-links=/opt/wheels -r requirements.lock
COPY drawpath ./drawpath
COPY static ./static
RUN mkdir -p /workbench
EXPOSE 8080
HEALTHCHECK --interval=5s --timeout=3s --start-period=4s CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=2)"]
CMD ["python","-m","drawpath.web"]
