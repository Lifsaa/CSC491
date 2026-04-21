FROM rayproject/ray:2.46.0

# Prebuilt Box2D binary (avoids gcc+swig in the image)
RUN conda install -y -q -c conda-forge box2d-py && conda clean -afy

# CPU-only torch from the pytorch index
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# Other Python deps from PyPI
RUN pip install --no-cache-dir \
    gymnasium \
    pygame