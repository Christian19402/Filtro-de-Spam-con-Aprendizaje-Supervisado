from typing import List, Tuple
from spam_filter import SpamFilter


def evaluate_classifier(classifier: SpamFilter, test_data: List[Tuple[str, str]]) -> Tuple[float, float, float, float]:
    """
    Evalúa el rendimiento del clasificador en un conjunto de prueba.
    
    Args:
        classifier: Clasificador entrenado
        test_data: Lista de tuplas (texto_correo, etiqueta_verdadera)
        
    Returns:
        Tupla (accuracy, precision, recall, f1_score)
    """
    true_positives = 0  # Spam clasificado como spam
    false_positives = 0  # Ham clasificado como spam
    false_negatives = 0  # Spam clasificado como ham
    true_negatives = 0   # Ham clasificado como ham
    
    for email_text, true_label in test_data:
        predicted_label, _ = classifier.predict(email_text)
        
        if true_label == 'spam' and predicted_label == 'spam':
            true_positives += 1
        elif true_label == 'ham' and predicted_label == 'spam':
            false_positives += 1
        elif true_label == 'spam' and predicted_label == 'ham':
            false_negatives += 1
        else:  # ham clasificado como ham
            true_negatives += 1
    
    # Calcular métricas
    total = len(test_data)
    accuracy = (true_positives + true_negatives) / total if total > 0 else 0.0
    
    # Precision: de todos los que predijimos como spam, ¿cuántos eran realmente spam?
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    
    # Recall: de todos los spam reales, ¿cuántos detectamos?
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    
    # F1-Score: media armónica de precision y recall
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return accuracy, precision, recall, f1_score


def print_confusion_matrix(classifier: SpamFilter, test_data: List[Tuple[str, str]]):
    """
    Imprime la matriz de confusión del clasificador.
    
    Args:
        classifier: Clasificador entrenado
        test_data: Lista de tuplas (texto_correo, etiqueta_verdadera)
    """
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    true_negatives = 0
    
    for email_text, true_label in test_data:
        predicted_label, _ = classifier.predict(email_text)
        
        if true_label == 'spam' and predicted_label == 'spam':
            true_positives += 1
        elif true_label == 'ham' and predicted_label == 'spam':
            false_positives += 1
        elif true_label == 'spam' and predicted_label == 'ham':
            false_negatives += 1
        else:
            true_negatives += 1
    
    print("\nMATRIZ DE CONFUSIÓN:")
    print(" " * 25 + "Predicción")
    print(" " * 15 + "Spam" + " " * 10 + "Ham")
    print("Real    Spam" + f"    {true_positives:4d}" + f"    {false_negatives:4d}")
    print("        Ham " + f"    {false_positives:4d}" + f"    {true_negatives:4d}")
    print()
