from spam_filter import SpamFilter
import sys


def predict_email(email_text: str, model_path: str = 'spam_filter_model.json'):
    """
    Predice si un correo es spam o ham usando un modelo entrenado.
    
    Args:
        email_text: Texto del correo a clasificar
        model_path: Ruta al archivo del modelo entrenado
    """
    # Cargar el modelo
    try:
        classifier = SpamFilter()
        classifier.load_model(model_path)
        print(f"Modelo cargado desde: {model_path}\n")
    except FileNotFoundError:
        print(f"Error: No se encontró el modelo en {model_path}")
        print("Por favor, ejecuta primero train.py para entrenar el modelo.")
        return
    
    # Realizar predicción
    predicted_label, probability = classifier.predict(email_text)
    
    # Mostrar resultado
    print("=" * 60)
    print("PREDICCIÓN DEL FILTRO DE SPAM")
    print("=" * 60)
    print(f"\nCorreo: {email_text}")
    print(f"\nResultado: {predicted_label.upper()}")
    print(f"Probabilidad: {probability:.4f} ({probability*100:.2f}%)")
    print("=" * 60)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Ejemplo de uso interactivo
        print("Uso: python predict.py \"texto del correo\"")
        print("\nEjemplo:")
        print('python predict.py "Ganaste un premio millonario! Haz clic aquí ahora!"')
        print("\nO ingresa el texto del correo:")
        email_text = input("> ")
        if email_text:
            predict_email(email_text)
    else:
        email_text = " ".join(sys.argv[1:])
        predict_email(email_text)
