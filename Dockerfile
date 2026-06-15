# Imagen oficial PyTorch + CUDA
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn8-runtime

# Evita archivos .pyc y mejora logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Directorio principal
WORKDIR /app

# Actualizar pip
RUN pip install --upgrade pip

# Copiar dependencias primero
COPY requirements.txt .

# Instalar dependencias
RUN pip install --no-cache-dir -r requirements.txt

# Crear estructura interna
RUN mkdir -p /app/src \
             /app/data \
             /app/models

# Copiar proyecto
COPY . .

# Comando por defecto
CMD ["bash"]