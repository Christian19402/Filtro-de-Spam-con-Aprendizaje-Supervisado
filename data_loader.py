"""
Utilidades para cargar y preparar datos de entrenamiento
"""

import random
from typing import List, Tuple


def load_sample_data() -> List[Tuple[str, str]]:
    """
    Carga datos de ejemplo para entrenamiento.
    En un caso real, estos datos vendrían de un archivo o base de datos.
    
    Returns:
        Lista de tuplas (texto_correo, etiqueta) donde etiqueta es 'spam' o 'ham'
    """
    # Correos spam de ejemplo
    spam_emails = [
        ("Ganaste un premio millonario! Haz clic aquí para reclamar tu dinero ahora!", "spam"),
        ("URGENTE: Tu cuenta bancaria ha sido suspendida. Verifica tu información inmediatamente.", "spam"),
        ("Oferta exclusiva: 90% de descuento en productos de lujo. Solo por tiempo limitado!", "spam"),
        ("Has sido seleccionado para recibir un iPhone gratis. Completa el formulario ahora.", "spam"),
        ("Tu tarjeta de crédito ha sido bloqueada. Llama al número de emergencia ahora.", "spam"),
        ("Herencia millonaria esperando por ti. Responde este correo para reclamar.", "spam"),
        ("Oferta especial: Viagra, Cialis y más medicamentos sin receta. Envío discreto.", "spam"),
        ("Has ganado un viaje gratis a las Bahamas. Haz clic aquí para reclamar tu premio.", "spam"),
        ("Tu cuenta de PayPal necesita verificación. Haz clic en el enlace para continuar.", "spam"),
        ("Oferta increíble: Préstamos sin verificación de crédito. Aprobación instantánea.", "spam"),
        ("Tu suscripción ha expirado. Renueva ahora con 50% de descuento especial.", "spam"),
        ("Alerta de seguridad: Actividad sospechosa detectada en tu cuenta. Verifica ahora.", "spam"),
        ("Gana dinero fácil trabajando desde casa. Sin experiencia necesaria. Empieza hoy.", "spam"),
        ("Tu paquete no pudo ser entregado. Haz clic aquí para reprogramar la entrega.", "spam"),
        ("Oferta flash: Productos electrónicos con 80% de descuento. Solo hoy!", "spam"),
        ("Has sido elegido para participar en una encuesta pagada. Gana $500 fácilmente.", "spam"),
        ("Tu factura está pendiente. Paga ahora para evitar cargos adicionales.", "spam"),
        ("Oferta exclusiva para ti: Préstamos personales con tasa de interés cero.", "spam"),
        ("Tu cuenta de Netflix ha sido suspendida. Actualiza tu método de pago ahora.", "spam"),
        ("Gana un automóvil nuevo gratis. Completa el formulario para participar.", "spam"),
    ]
    
    # Correos ham (legítimos) de ejemplo
    ham_emails = [
        ("Reunión de trabajo programada para mañana a las 10:00 AM en la sala de conferencias.", "ham"),
        ("Gracias por tu compra. Tu pedido número 12345 ha sido enviado y llegará en 3-5 días.", "ham"),
        ("Recordatorio: La presentación del proyecto está programada para el próximo viernes.", "ham"),
        ("Confirmación de cita médica: Tu cita es el 15 de marzo a las 2:30 PM.", "ham"),
        ("Tu factura de servicios públicos está lista. El monto a pagar es $125.50.", "ham"),
        ("Actualización del proyecto: Hemos completado la fase 2. Revisa el informe adjunto.", "ham"),
        ("Invitación a la conferencia anual de tecnología. El evento será el 20 de abril.", "ham"),
        ("Recibo de pago: Tu pago de $250.00 ha sido procesado exitosamente.", "ham"),
        ("Notificación de entrega: Tu paquete ha sido entregado en la dirección registrada.", "ham"),
        ("Recordatorio de reunión: Por favor confirma tu asistencia a la reunión del equipo.", "ham"),
        ("Actualización de cuenta: Tu contraseña ha sido cambiada exitosamente.", "ham"),
        ("Confirmación de reserva: Tu reserva de hotel ha sido confirmada para el 10 de mayo.", "ham"),
        ("Notificación: Tu suscripción se renovará automáticamente el próximo mes.", "ham"),
        ("Gracias por contactarnos. Hemos recibido tu consulta y te responderemos pronto.", "ham"),
        ("Recordatorio de evento: La reunión de padres y maestros es mañana a las 6 PM.", "ham"),
        ("Confirmación de vuelo: Tu vuelo está confirmado para el 25 de marzo a las 8:00 AM.", "ham"),
        ("Actualización de estado: Tu solicitud ha sido aprobada. Revisa los detalles adjuntos.", "ham"),
        ("Notificación importante: El sistema estará en mantenimiento el domingo de 2-4 AM.", "ham"),
        ("Gracias por tu donación. Tu contribución hace una gran diferencia en nuestra causa.", "ham"),
        ("Confirmación de inscripción: Te has inscrito exitosamente en el curso de programación.", "ham"),
    ]
    
    # Combinar y mezclar los datos
    all_emails = spam_emails + ham_emails
    random.shuffle(all_emails)
    
    return all_emails


def split_data(data: List[Tuple[str, str]], test_size: float = 0.2) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Divide los datos en conjunto de entrenamiento y prueba.
    
    Args:
        data: Lista de tuplas (texto, etiqueta)
        test_size: Proporción de datos para prueba (0.0 a 1.0)
        
    Returns:
        Tupla (datos_entrenamiento, datos_prueba)
    """
    # Separar por clase para mantener proporción
    spam_data = [item for item in data if item[1] == 'spam']
    ham_data = [item for item in data if item[1] == 'ham']
    
    # Calcular tamaños
    spam_test_size = int(len(spam_data) * test_size)
    ham_test_size = int(len(ham_data) * test_size)
    
    # Dividir
    spam_test = spam_data[:spam_test_size]
    spam_train = spam_data[spam_test_size:]
    
    ham_test = ham_data[:ham_test_size]
    ham_train = ham_data[ham_test_size:]
    
    # Combinar
    train_data = spam_train + ham_train
    test_data = spam_test + ham_test
    
    # Mezclar
    random.shuffle(train_data)
    random.shuffle(test_data)
    
    return train_data, test_data
