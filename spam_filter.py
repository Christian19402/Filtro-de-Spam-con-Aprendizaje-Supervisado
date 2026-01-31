import re
import math
from collections import defaultdict
from typing import List, Dict, Tuple
import json


class SpamFilter:
    """
    Clasificador de spam usando el algoritmo Naive Bayes.
    
    Basado en el enfoque probabilístico descrito en:
    Russell, S. & Norvig, P. (2020). Artificial Intelligence: A Modern Approach
    """
    
    def __init__(self):
        """Inicializa el clasificador de spam."""
        # Vocabulario: todas las palabras únicas en el corpus
        self.vocabulary = set()
        
        # Contadores de palabras por clase
        self.word_counts_spam = defaultdict(int)
        self.word_counts_ham = defaultdict(int)
        
        # Contadores de documentos
        self.spam_count = 0
        self.ham_count = 0
        
        # Probabilidades a priori
        self.prior_spam = 0.0
        self.prior_ham = 0.0
        
        # Parámetro de suavizado (Laplace smoothing)
        self.alpha = 1.0
        
        # Tamaño del vocabulario
        self.vocab_size = 0
    
    def preprocess(self, text: str) -> List[str]:
        """
        Preprocesa el texto: convierte a minúsculas, tokeniza y limpia.
        
        Args:
            text: Texto del correo electrónico
            
        Returns:
            Lista de tokens (palabras) procesadas
        """
        # Convertir a minúsculas
        text = text.lower()
        
        # Remover caracteres especiales, mantener solo letras y números
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        
        # Tokenizar (dividir en palabras)
        tokens = text.split()
        
        # Filtrar palabras muy cortas (menos de 2 caracteres)
        tokens = [token for token in tokens if len(token) >= 2]
        
        return tokens
    
    def train(self, emails: List[Tuple[str, str]]):
        """
        Entrena el clasificador con un conjunto de correos etiquetados.
        
        Args:
            emails: Lista de tuplas (texto_correo, etiqueta)
                   donde etiqueta es 'spam' o 'ham'
        """
        # Construir vocabulario y contar palabras
        for email_text, label in emails:
            tokens = self.preprocess(email_text)
            
            # Actualizar vocabulario
            self.vocabulary.update(tokens)
            
            # Contar documentos
            if label == 'spam':
                self.spam_count += 1
                for token in tokens:
                    self.word_counts_spam[token] += 1
            else:  # ham (correo legítimo)
                self.ham_count += 1
                for token in tokens:
                    self.word_counts_ham[token] += 1
        
        # Calcular probabilidades a priori
        total_docs = self.spam_count + self.ham_count
        if total_docs > 0:
            self.prior_spam = self.spam_count / total_docs
            self.prior_ham = self.ham_count / total_docs
        
        # Tamaño del vocabulario
        self.vocab_size = len(self.vocabulary)
    
    def calculate_word_probability(self, word: str, is_spam: bool) -> float:
        """
        Calcula P(palabra | clase) usando suavizado de Laplace.
        
        Args:
            word: Palabra a evaluar
            is_spam: True si es spam, False si es ham
            
        Returns:
            Probabilidad condicional P(palabra | clase)
        """
        if is_spam:
            word_count = self.word_counts_spam[word]
            total_words = sum(self.word_counts_spam.values())
        else:
            word_count = self.word_counts_ham[word]
            total_words = sum(self.word_counts_ham.values())
        
        # Suavizado de Laplace (add-one smoothing)
        # P(palabra | clase) = (count(palabra, clase) + alpha) / (total_palabras_clase + alpha * vocab_size)
        numerator = word_count + self.alpha
        denominator = total_words + self.alpha * self.vocab_size
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator
    
    def predict(self, email_text: str) -> Tuple[str, float]:
        """
        Clasifica un correo como spam o ham.
        
        Args:
            email_text: Texto del correo a clasificar
            
        Returns:
            Tupla (etiqueta, probabilidad) donde etiqueta es 'spam' o 'ham'
        """
        tokens = self.preprocess(email_text)
        
        # Inicializar log-probabilidades (usamos log para evitar underflow)
        log_prob_spam = math.log(self.prior_spam) if self.prior_spam > 0 else float('-inf')
        log_prob_ham = math.log(self.prior_ham) if self.prior_ham > 0 else float('-inf')
        
        # Calcular probabilidad conjunta usando Naive Bayes
        # P(clase | palabras) ∝ P(clase) * ∏ P(palabra | clase)
        for token in tokens:
            if token in self.vocabulary:
                prob_word_given_spam = self.calculate_word_probability(token, is_spam=True)
                prob_word_given_ham = self.calculate_word_probability(token, is_spam=False)
                
                # Usar log para evitar problemas numéricos
                if prob_word_given_spam > 0:
                    log_prob_spam += math.log(prob_word_given_spam)
                if prob_word_given_ham > 0:
                    log_prob_ham += math.log(prob_word_given_ham)
        
        # Convertir de log-probabilidades a probabilidades
        # Usamos la técnica de normalización para evitar overflow
        max_log_prob = max(log_prob_spam, log_prob_ham)
        prob_spam = math.exp(log_prob_spam - max_log_prob)
        prob_ham = math.exp(log_prob_ham - max_log_prob)
        
        # Normalizar
        total_prob = prob_spam + prob_ham
        if total_prob > 0:
            prob_spam /= total_prob
            prob_ham /= total_prob
        
        # Decidir la clase
        if prob_spam > prob_ham:
            return ('spam', prob_spam)
        else:
            return ('ham', prob_ham)
    
    def save_model(self, filepath: str):
        """Guarda el modelo entrenado en un archivo JSON."""
        model_data = {
            'vocabulary': list(self.vocabulary),
            'word_counts_spam': dict(self.word_counts_spam),
            'word_counts_ham': dict(self.word_counts_ham),
            'spam_count': self.spam_count,
            'ham_count': self.ham_count,
            'prior_spam': self.prior_spam,
            'prior_ham': self.prior_ham,
            'alpha': self.alpha,
            'vocab_size': self.vocab_size
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
    
    def load_model(self, filepath: str):
        """Carga un modelo entrenado desde un archivo JSON."""
        with open(filepath, 'r', encoding='utf-8') as f:
            model_data = json.load(f)
        
        self.vocabulary = set(model_data['vocabulary'])
        self.word_counts_spam = defaultdict(int, model_data['word_counts_spam'])
        self.word_counts_ham = defaultdict(int, model_data['word_counts_ham'])
        self.spam_count = model_data['spam_count']
        self.ham_count = model_data['ham_count']
        self.prior_spam = model_data['prior_spam']
        self.prior_ham = model_data['prior_ham']
        self.alpha = model_data.get('alpha', 1.0)
        self.vocab_size = model_data['vocab_size']
