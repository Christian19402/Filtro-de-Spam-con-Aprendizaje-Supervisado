import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
from spam_filter import SpamFilter
from data_loader import load_sample_data, split_data
from evaluation import evaluate_classifier
import threading


class SpamFilterGUI:
    """Interfaz gráfica para el filtro de spam."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Filtro de Spam - Aprendizaje Supervisado")
        self.root.geometry("900x700")
        self.root.configure(bg='#f0f0f0')
        
        self.classifier = None
        self.model_loaded = False
        
        self.setup_ui()
    
    def setup_ui(self):
        """Configura la interfaz de usuario."""
        # Título principal
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill=tk.X, padx=0, pady=0)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame,
            text="Filtro de Spam con IA",
            font=('Arial', 24, 'bold'),
            fg='white',
            bg='#2c3e50'
        )
        title_label.pack(pady=20)
        
        subtitle_label = tk.Label(
            title_frame,
            text="Clasificador Naive Bayes - Aprendizaje Supervisado",
            font=('Arial', 10),
            fg='#ecf0f1',
            bg='#2c3e50'
        )
        subtitle_label.pack()
        
        # Notebook para pestañas
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Pestaña 1: Clasificar Correo
        classify_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(classify_frame, text="Clasificar Correo")
        self.setup_classify_tab(classify_frame)
        
        # Pestaña 2: Entrenar Modelo
        train_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(train_frame, text="Entrenar Modelo")
        self.setup_train_tab(train_frame)
        
        # Pestaña 3: Estadísticas
        stats_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(stats_frame, text="Estadísticas del Modelo")
        self.setup_stats_tab(stats_frame)
    
    def setup_classify_tab(self, parent):
        """Configura la pestaña de clasificación."""
        # Frame principal con padding
        main_frame = tk.Frame(parent, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título de sección
        section_title = tk.Label(
            main_frame,
            text="Clasificar Nuevo Correo",
            font=('Arial', 16, 'bold'),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        section_title.pack(pady=(0, 15))
        
        # Área de texto para ingresar correo
        input_label = tk.Label(
            main_frame,
            text="Ingresa el texto del correo:",
            font=('Arial', 11),
            bg='#f0f0f0',
            anchor='w'
        )
        input_label.pack(fill=tk.X, pady=(0, 5))
        
        self.email_text = scrolledtext.ScrolledText(
            main_frame,
            height=12,
            font=('Arial', 10),
            wrap=tk.WORD,
            bg='white',
            fg='#2c3e50',
            relief=tk.SOLID,
            borderwidth=1
        )
        self.email_text.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        self.email_text.insert('1.0', 'Ejemplo: "Ganaste un premio millonario! Haz clic aquí ahora!"')
        self.email_text.config(fg='gray')
        
        # Evento para limpiar placeholder
        def clear_placeholder(event):
            if self.email_text.get('1.0', tk.END).strip() == 'Ejemplo: "Ganaste un premio millonario! Haz clic aquí ahora!"':
                self.email_text.delete('1.0', tk.END)
                self.email_text.config(fg='#2c3e50')
        
        self.email_text.bind('<FocusIn>', clear_placeholder)
        
        # Botón de clasificación
        classify_btn = tk.Button(
            main_frame,
            text="Clasificar Correo",
            font=('Arial', 12, 'bold'),
            bg='#3498db',
            fg='white',
            activebackground='#2980b9',
            activeforeground='white',
            relief=tk.FLAT,
            padx=20,
            pady=10,
            cursor='hand2',
            command=self.classify_email
        )
        classify_btn.pack(pady=10)
        
        # Frame para resultado
        result_frame = tk.Frame(main_frame, bg='white', relief=tk.SOLID, borderwidth=2)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        
        result_label = tk.Label(
            result_frame,
            text="Resultado:",
            font=('Arial', 12, 'bold'),
            bg='white',
            anchor='w'
        )
        result_label.pack(fill=tk.X, padx=15, pady=(15, 5))
        
        self.result_text = tk.Label(
            result_frame,
            text="Ingresa un correo y haz clic en 'Clasificar Correo'",
            font=('Arial', 14),
            bg='white',
            fg='#7f8c8d',
            wraplength=800,
            justify=tk.LEFT
        )
        self.result_text.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))
        
        # Indicador de probabilidad
        self.probability_label = tk.Label(
            result_frame,
            text="",
            font=('Arial', 11),
            bg='white',
            fg='#7f8c8d'
        )
        self.probability_label.pack(padx=15, pady=(0, 15))
    
    def setup_train_tab(self, parent):
        """Configura la pestaña de entrenamiento."""
        main_frame = tk.Frame(parent, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        section_title = tk.Label(
            main_frame,
            text="Entrenar el Clasificador",
            font=('Arial', 16, 'bold'),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        section_title.pack(pady=(0, 20))
        
        # Información
        info_text = (
            "El modelo se entrenará con un conjunto de correos previamente etiquetados.\n"
            "Este proceso puede tomar unos segundos."
        )
        info_label = tk.Label(
            main_frame,
            text=info_text,
            font=('Arial', 10),
            bg='#f0f0f0',
            fg='#7f8c8d',
            justify=tk.LEFT
        )
        info_label.pack(pady=(0, 20))
        
        # Botón de entrenar
        train_btn = tk.Button(
            main_frame,
            text="Entrenar Modelo",
            font=('Arial', 12, 'bold'),
            bg='#27ae60',
            fg='white',
            activebackground='#229954',
            activeforeground='white',
            relief=tk.FLAT,
            padx=30,
            pady=15,
            cursor='hand2',
            command=self.train_model
        )
        train_btn.pack(pady=20)
        
        # Área de progreso
        self.progress_var = tk.StringVar(value="Listo para entrenar")
        progress_label = tk.Label(
            main_frame,
            textvariable=self.progress_var,
            font=('Arial', 11),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        progress_label.pack(pady=10)
        
        # Barra de progreso
        self.progress_bar = ttk.Progressbar(
            main_frame,
            mode='indeterminate',
            length=400
        )
        self.progress_bar.pack(pady=10)
        
        # Frame para resultados del entrenamiento
        results_frame = tk.LabelFrame(
            main_frame,
            text="Resultados del Entrenamiento",
            font=('Arial', 11, 'bold'),
            bg='#f0f0f0',
            fg='#2c3e50',
            padx=15,
            pady=15
        )
        results_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        
        self.train_results_text = scrolledtext.ScrolledText(
            results_frame,
            height=12,
            font=('Consolas', 10),
            bg='white',
            fg='#2c3e50',
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.train_results_text.pack(fill=tk.BOTH, expand=True)
    
    def setup_stats_tab(self, parent):
        """Configura la pestaña de estadísticas."""
        main_frame = tk.Frame(parent, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        section_title = tk.Label(
            main_frame,
            text="Estadísticas del Modelo",
            font=('Arial', 16, 'bold'),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        section_title.pack(pady=(0, 20))
        
        # Frame para estadísticas
        stats_frame = tk.Frame(main_frame, bg='white', relief=tk.SOLID, borderwidth=1)
        stats_frame.pack(fill=tk.BOTH, expand=True)
        
        self.stats_text = scrolledtext.ScrolledText(
            stats_frame,
            height=20,
            font=('Consolas', 11),
            bg='white',
            fg='#2c3e50',
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.stats_text.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Botón para actualizar estadísticas
        refresh_btn = tk.Button(
            main_frame,
            text="Actualizar Estadísticas",
            font=('Arial', 11),
            bg='#95a5a6',
            fg='white',
            activebackground='#7f8c8d',
            activeforeground='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor='hand2',
            command=self.update_stats
        )
        refresh_btn.pack(pady=10)
    
    def classify_email(self):
        """Clasifica el correo ingresado."""
        if not self.model_loaded:
            # Intentar cargar el modelo
            try:
                self.classifier = SpamFilter()
                self.classifier.load_model('spam_filter_model.json')
                self.model_loaded = True
            except FileNotFoundError:
                messagebox.showerror(
                    "Error",
                    "No se encontró un modelo entrenado.\n"
                    "Por favor, ve a la pestaña 'Entrenar Modelo' y entrena el clasificador primero."
                )
                return
        
        # Obtener texto del correo
        email_content = self.email_text.get('1.0', tk.END).strip()
        
        if not email_content or email_content == 'Ejemplo: "Ganaste un premio millonario! Haz clic aquí ahora!"':
            messagebox.showwarning("Advertencia", "Por favor, ingresa un correo para clasificar.")
            return
        
        # Clasificar
        try:
            predicted_label, probability = self.classifier.predict(email_content)
            
            # Actualizar resultado
            if predicted_label == 'spam':
                result_text = f"⚠️ CORREO SPAM DETECTADO"
                color = '#e74c3c'
                bg_color = '#fee'
            else:
                result_text = f"✓ CORREO LEGÍTIMO"
                color = '#27ae60'
                bg_color = '#efe'
            
            self.result_text.config(
                text=result_text,
                fg=color,
                font=('Arial', 16, 'bold')
            )
            
            # Actualizar probabilidad
            prob_percent = probability * 100
            self.probability_label.config(
                text=f"Confianza: {prob_percent:.2f}%",
                fg=color,
                font=('Arial', 12)
            )
            
            # Cambiar color de fondo del frame de resultado
            result_frame = self.result_text.master
            result_frame.config(bg=bg_color)
            for widget in result_frame.winfo_children():
                if isinstance(widget, tk.Label):
                    widget.config(bg=bg_color)
        
        except Exception as e:
            messagebox.showerror("Error", f"Error al clasificar el correo:\n{str(e)}")
    
    def train_model(self):
        """Entrena el modelo en un hilo separado."""
        def train_thread():
            try:
                self.progress_var.set("Cargando datos...")
                self.progress_bar.start(10)
                
                # Cargar datos
                emails = load_sample_data()
                train_data, test_data = split_data(emails, test_size=0.2)
                
                self.progress_var.set("Entrenando modelo...")
                
                # Crear y entrenar clasificador
                self.classifier = SpamFilter()
                self.classifier.train(train_data)
                self.model_loaded = True
                
                self.progress_var.set("Evaluando modelo...")
                
                # Evaluar
                accuracy, precision, recall, f1 = evaluate_classifier(self.classifier, test_data)
                
                # Guardar modelo
                self.classifier.save_model('spam_filter_model.json')
                
                self.progress_bar.stop()
                self.progress_var.set("Entrenamiento completado!")
                
                # Mostrar resultados
                results = f"""
═══════════════════════════════════════════════════════
  ENTRENAMIENTO COMPLETADO EXITOSAMENTE
═══════════════════════════════════════════════════════

ESTADÍSTICAS DEL MODELO:
  • Tamaño del vocabulario: {self.classifier.vocab_size}
  • Correos spam en entrenamiento: {self.classifier.spam_count}
  • Correos ham en entrenamiento: {self.classifier.ham_count}
  • Probabilidad a priori spam: {self.classifier.prior_spam:.4f}
  • Probabilidad a priori ham: {self.classifier.prior_ham:.4f}

RESULTADOS DE EVALUACIÓN:
  • Precisión (Accuracy): {accuracy:.4f} ({accuracy*100:.2f}%)
  • Precisión (Precision): {precision:.4f}
  • Recuperación (Recall): {recall:.4f}
  • F1-Score: {f1:.4f}

Modelo guardado en: spam_filter_model.json

El modelo está listo para usar en la pestaña "Clasificar Correo".
"""
                
                self.train_results_text.config(state=tk.NORMAL)
                self.train_results_text.delete('1.0', tk.END)
                self.train_results_text.insert('1.0', results)
                self.train_results_text.config(state=tk.DISABLED)
                
                # Actualizar estadísticas
                self.update_stats()
                
                messagebox.showinfo(
                    "Éxito",
                    f"Modelo entrenado exitosamente!\n\n"
                    f"Accuracy: {accuracy*100:.2f}%\n"
                    f"F1-Score: {f1:.4f}"
                )
            
            except Exception as e:
                self.progress_bar.stop()
                self.progress_var.set("Error durante el entrenamiento")
                messagebox.showerror("Error", f"Error al entrenar el modelo:\n{str(e)}")
        
        # Iniciar entrenamiento en hilo separado
        thread = threading.Thread(target=train_thread, daemon=True)
        thread.start()
    
    def update_stats(self):
        """Actualiza las estadísticas del modelo."""
        if not self.model_loaded:
            try:
                self.classifier = SpamFilter()
                self.classifier.load_model('spam_filter_model.json')
                self.model_loaded = True
            except FileNotFoundError:
                stats = "No hay modelo entrenado disponible.\n\nPor favor, ve a la pestaña 'Entrenar Modelo' para entrenar el clasificador."
                self.stats_text.config(state=tk.NORMAL)
                self.stats_text.delete('1.0', tk.END)
                self.stats_text.insert('1.0', stats)
                self.stats_text.config(state=tk.DISABLED)
                return
        
        stats = f"""
═══════════════════════════════════════════════════════
  ESTADÍSTICAS DEL MODELO
═══════════════════════════════════════════════════════

INFORMACIÓN GENERAL:
  • Tamaño del vocabulario: {self.classifier.vocab_size} palabras
  • Correos spam en entrenamiento: {self.classifier.spam_count}
  • Correos ham en entrenamiento: {self.classifier.ham_count}
  • Total de correos de entrenamiento: {self.classifier.spam_count + self.classifier.ham_count}

PROBABILIDADES A PRIORI:
  • P(Spam): {self.classifier.prior_spam:.4f} ({self.classifier.prior_spam*100:.2f}%)
  • P(Ham): {self.classifier.prior_ham:.4f} ({self.classifier.prior_ham*100:.2f}%)

PARÁMETROS:
  • Suavizado de Laplace (α): {self.classifier.alpha}

PALABRAS MÁS FRECUENTES EN SPAM:
"""
        
        # Obtener palabras más frecuentes en spam
        spam_words = sorted(
            self.classifier.word_counts_spam.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        for i, (word, count) in enumerate(spam_words, 1):
            stats += f"  {i:2d}. {word:20s} ({count:3d} ocurrencias)\n"
        
        stats += "\nPALABRAS MÁS FRECUENTES EN HAM:\n"
        
        # Obtener palabras más frecuentes en ham
        ham_words = sorted(
            self.classifier.word_counts_ham.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        for i, (word, count) in enumerate(ham_words, 1):
            stats += f"  {i:2d}. {word:20s} ({count:3d} ocurrencias)\n"
        
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete('1.0', tk.END)
        self.stats_text.insert('1.0', stats)
        self.stats_text.config(state=tk.DISABLED)


def main():
    """Función principal para ejecutar la GUI."""
    root = tk.Tk()
    app = SpamFilterGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
