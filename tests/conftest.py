import os
import tempfile

# antes de importar nada de tactica: datos de prueba en una carpeta temporal
os.environ["TACTICA_DATA"] = tempfile.mkdtemp()
os.environ["TACTICA_EMBEDDED_WORKER"] = "0"
