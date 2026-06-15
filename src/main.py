from transformers import pipeline
import torch
import pprint


print("=" * 50)
print("VERIFICACIÓN DEL ENTORNO")
print("=" * 50)

print("PyTorch:", torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\n" + "=" * 50)
print("INICIALIZANDO MOTOR DE INFERENCIA")
print("=" * 50)

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
print(f"Cargando {model_id} optimizado para 5GB VRAM...")


pipe = pipeline(
    "text-generation",
    model=model_id,
    # torch.bfloat16 reduce el tamaño del modelo a la mitad (aprox 3GB) sin perder inteligencia.
    # Es vital para que encaje en tus 5GB de VRAM.
    torch_dtype=torch.bfloat16, 
    # device_map="auto" distribuye la memoria eficientemente (mejor que forzar device=0)
    device_map="auto" 
)

usuario = input("\nEscribe un prompt: ")

# FORMATO "INSTRUCT"
# Qwen2.5-Instruct no entiende bien texto plano. Necesita roles (system, user, assistant).
mensajes = [
    {"role": "system", "content": "Eres un ingeniero informático experto. Respondes de forma clara, directa y en español."},
    {"role": "user", "content": usuario},
]

print("\nGenerando respuesta...\n")

# Ejecución de la inferencia
resultado = pipe(
    mensajes,
    max_new_tokens=256,    # Aumentado para que no se corte la respuesta a la mitad
    temperature=0.7,       # 0.7 da un buen balance entre creatividad y precisión técnica
    do_sample=True,
    # Evita que el modelo repita el prompt en su salida
    return_full_text=False 
)

print("=" * 50)
print("RESPUESTA DEL MODELO:")
print("=" * 50)
pprint.pprint(resultado) 
# El pipeline devuelve una lista de mensajes. Extraemos el contenido del último (el del asistente).
respuesta_final = resultado[0]["generated_text"] #[-1]["content"]
print(respuesta_final)