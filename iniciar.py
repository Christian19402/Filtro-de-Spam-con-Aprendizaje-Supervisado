import sys
import os

# Asegurar que estamos en el directorio correcto
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

try:
    from gui import main
    
    if __name__ == "__main__":
        print("Iniciando Filtro de Spam...")
        print("Cargando interfaz gráfica...")
        main()
except ImportError as e:
    print(f"Error al importar módulos: {e}")
    print("\nAsegúrate de que todos los archivos estén en el mismo directorio.")
    sys.exit(1)
except Exception as e:
    print(f"Error al iniciar la aplicación: {e}")
    sys.exit(1)
