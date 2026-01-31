from spam_filter import SpamFilter
from data_loader import load_sample_data, split_data
from evaluation import evaluate_classifier
import json


def train_spam_filter():
    """Función principal para entrenar el clasificador."""
    print("=" * 60)
    print("ENTRENAMIENTO DEL FILTRO DE SPAM")
    print("=" * 60)
    print()
    
    # Cargar datos
    print("Cargando datos de entrenamiento...")
    emails = load_sample_data()
    print(f"Total de correos cargados: {len(emails)}")
    
    # Dividir en conjunto de entrenamiento y prueba
    train_data, test_data = split_data(emails, test_size=0.2)
    print(f"Correos de entrenamiento: {len(train_data)}")
    print(f"Correos de prueba: {len(test_data)}")
    print()
    
    # Crear y entrenar el clasificador
    print("Entrenando el clasificador...")
    classifier = SpamFilter()
    classifier.train(train_data)
    print("[OK] Entrenamiento completado")
    print()
    
    # Mostrar estadísticas del modelo
    print("ESTADÍSTICAS DEL MODELO:")
    print(f"  - Tamaño del vocabulario: {classifier.vocab_size}")
    print(f"  - Correos spam en entrenamiento: {classifier.spam_count}")
    print(f"  - Correos ham en entrenamiento: {classifier.ham_count}")
    print(f"  - Probabilidad a priori spam: {classifier.prior_spam:.4f}")
    print(f"  - Probabilidad a priori ham: {classifier.prior_ham:.4f}")
    print()
    
    # Evaluar en conjunto de prueba
    print("Evaluando en conjunto de prueba...")
    accuracy, precision, recall, f1 = evaluate_classifier(classifier, test_data)
    
    print()
    print("RESULTADOS DE EVALUACIÓN:")
    print(f"  - Precisión (Accuracy): {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  - Precisión (Precision): {precision:.4f}")
    print(f"  - Recuperación (Recall): {recall:.4f}")
    print(f"  - F1-Score: {f1:.4f}")
    print()
    
    # Guardar el modelo
    model_path = 'spam_filter_model.json'
    classifier.save_model(model_path)
    print(f"Modelo guardado en: {model_path}")
    print()
    
    # Ejemplos de predicción
    print("EJEMPLOS DE PREDICCIÓN:")
    print("-" * 60)
    
    example_emails = [
        ("Ganaste un premio millonario! Haz clic aquí ahora!", "spam"),
        ("Reunión de trabajo mañana a las 10:00 AM", "ham"),
        ("URGENTE: Tu cuenta ha sido suspendida. Verifica ahora", "spam"),
        ("Gracias por tu compra. Tu pedido ha sido enviado.", "ham")
    ]
    
    for email_text, true_label in example_emails:
        predicted_label, probability = classifier.predict(email_text)
        print(f"\nCorreo: {email_text[:50]}...")
        print(f"  Etiqueta verdadera: {true_label}")
        print(f"  Predicción: {predicted_label} (probabilidad: {probability:.4f})")
    
    print()
    print("=" * 60)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 60)


if __name__ == "__main__":
    train_spam_filter()
