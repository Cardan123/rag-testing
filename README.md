# RAG Evaluation System with RAGAS and DeepEval

Un sistema completo para evaluar sistemas RAG (Retrieval-Augmented Generation) utilizando los frameworks RAGAS y DeepEval.

## 🚀 Características

- **Sistema RAG completo** basado en LangChain y ChromaDB
- **Evaluación con RAGAS**: Métricas especializadas para sistemas RAG
- **Evaluación con DeepEval**: Suite completa de métricas incluyendo detección de sesgo y toxicidad
- **Comparación de frameworks**: Herramientas para comparar resultados entre RAGAS y DeepEval
- **Visualizaciones interactivas**: Gráficos y reportes detallados
- **Dataset de prueba incluido**: Preguntas y respuestas sobre IA y Machine Learning

## 📋 Requisitos Previos

- Python 3.8 o superior
- OpenAI API Key (requerido para las evaluaciones)

## 🛠️ Instalación

1. **Clonar o descargar el proyecto**:
```bash
cd /Users/cardan/Documents/CascadeProjects/rag-testing
```

2. **Instalar dependencias**:
```bash
pip install -r requirements.txt
```

3. **Configurar variables de entorno**:
```bash
cp .env.example .env
```

Editar `.env` y agregar tu OpenAI API key:
```
OPENAI_API_KEY=tu_api_key_aqui
```

## 🏗️ Estructura del Proyecto

```
rag-testing/
├── config.py                 # Configuración central del sistema
├── rag_system.py            # Implementación del sistema RAG
├── ragas_evaluation.py      # Módulo de evaluación con RAGAS
├── deepeval_evaluation.py   # Módulo de evaluación con DeepEval
├── comparison.py            # Utilidades para comparar frameworks
├── main.py                  # Script principal
├── requirements.txt         # Dependencias del proyecto
├── .env.example            # Plantilla de variables de entorno
├── data/
│   └── documents/          # Documentos para indexar
│       ├── artificial_intelligence.txt
│       └── machine_learning_basics.txt
├── evaluation/
│   └── test_dataset.json   # Dataset de evaluación
├── results/                # Resultados de evaluaciones (se crea automáticamente)
└── chroma_db/              # Base de datos vectorial (se crea automáticamente)
```

## 🚀 Uso Rápido

### Ejecutar evaluación completa (RAGAS + DeepEval)

```bash
python main.py --mode both
```

### Ejecutar solo RAGAS

```bash
python main.py --mode ragas
```

### Ejecutar solo DeepEval

```bash
python main.py --mode deepeval
```

### Usar documentos personalizados

```bash
python main.py --mode both --documents /ruta/a/tus/documentos --reset
```

### Comparar resultados existentes

```bash
python main.py --mode compare \
    --ragas-results results/ragas_aggregate_20240101_120000.json \
    --deepeval-results results/deepeval_aggregate_20240101_120000.json
```

## 📊 Métricas Evaluadas

### RAGAS
- **Faithfulness**: Consistencia factual de la respuesta con el contexto
- **Answer Relevancy**: Relevancia de la respuesta a la pregunta
- **Context Precision**: Ratio señal-ruido en contextos recuperados
- **Context Recall**: Si toda la información relevante es recuperada
- **Context Relevancy**: Relevancia del contexto recuperado
- **Answer Similarity**: Similitud semántica con ground truth
- **Answer Correctness**: Corrección de la respuesta

### DeepEval
- **Answer Relevancy**: Relevancia de la respuesta
- **Faithfulness**: Fidelidad al contexto
- **Contextual Precision**: Precisión del contexto
- **Contextual Recall**: Recall del contexto
- **Contextual Relevancy**: Relevancia del contexto
- **Hallucination Detection**: Detección de alucinaciones
- **Toxicity**: Detección de contenido tóxico
- **Bias**: Detección de sesgos
- **Answer Quality**: Calidad general de la respuesta

## 🔧 Uso Programático

### Ejemplo básico

```python
from rag_system import create_rag_system
from ragas_evaluation import RAGASEvaluator
from deepeval_evaluation import DeepEvalEvaluator

# Crear sistema RAG
rag_system = create_rag_system("data/documents")

# Evaluar con RAGAS
ragas_evaluator = RAGASEvaluator(rag_system)
ragas_results = ragas_evaluator.evaluate()
ragas_evaluator.print_summary()

# Evaluar con DeepEval
deepeval_evaluator = DeepEvalEvaluator(rag_system)
deepeval_results = deepeval_evaluator.evaluate()
deepeval_evaluator.print_summary()

# Comparar resultados
from comparison import compare_frameworks, visualize_comparison
comparison = compare_frameworks(ragas_results, deepeval_results)
visualize_comparison(comparison)
```

### Usar el sistema RAG independientemente

```python
from rag_system import RAGSystem

# Inicializar sistema
rag = RAGSystem()

# Cargar documentos
rag.initialize_from_documents("data/documents")

# Hacer una consulta
response = rag.query("¿Qué es el deep learning?")
print(response["answer"])
print("Fuentes:", response["source_documents"])
```

## 📈 Resultados y Visualizaciones

El sistema genera automáticamente:

1. **Resultados agregados** (JSON): Métricas promedio por framework
2. **Resultados detallados** (JSON): Resultados por cada pregunta de prueba
3. **Resultados en CSV**: Para análisis en Excel/Sheets
4. **Gráficos de comparación** (PNG): Visualización de métricas
5. **Gráficos interactivos** (HTML): Radar charts con Plotly
6. **Reportes en Markdown**: Resumen completo de la evaluación

Los resultados se guardan en la carpeta `results/` con timestamp.

## 🎯 Dataset de Evaluación

El dataset incluido (`evaluation/test_dataset.json`) contiene:
- 10 preguntas sobre IA y Machine Learning
- Respuestas ground truth
- Contextos esperados

### Formato del dataset

```json
{
  "test_cases": [
    {
      "question": "Pregunta aquí",
      "ground_truth": "Respuesta esperada",
      "expected_context": ["palabras", "clave", "esperadas"]
    }
  ]
}
```

## 🔄 Personalización

### Agregar nuevos documentos

1. Colocar documentos en `data/documents/`
2. Formatos soportados: `.txt`, `.pdf`, `.md`
3. Ejecutar con flag `--reset` para reindexar

### Modificar configuración

Editar `config.py` o variables de entorno:
- Modelos de embedding y LLM
- Tamaño de chunks
- Número de documentos a recuperar
- Batch sizes para evaluación

### Crear dataset personalizado

1. Crear JSON con formato especificado
2. Usar con flag `--test-dataset /ruta/a/dataset.json`

## 🐛 Solución de Problemas

### Error: "OPENAI_API_KEY is required"
- Asegurarse de configurar la API key en `.env`

### Error al cargar documentos
- Verificar que los documentos existen en la ruta especificada
- Comprobar formatos soportados

### Evaluación muy lenta
- Reducir batch size en configuración
- Usar menos métricas o un dataset más pequeño

## 📚 Referencias

- [RAGAS Documentation](https://docs.ragas.io/)
- [DeepEval Documentation](https://docs.confident-ai.com/)
- [LangChain Documentation](https://python.langchain.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:
1. Fork el proyecto
2. Crear una rama para tu feature
3. Commit tus cambios
4. Push a la rama
5. Abrir un Pull Request

## 📄 Licencia

Este proyecto es de código abierto y está disponible bajo la licencia MIT.

## 💡 Tips y Mejores Prácticas

1. **Para mejores resultados**: Usar documentos relevantes y bien estructurados
2. **Dataset de evaluación**: Incluir preguntas variadas que cubran diferentes aspectos
3. **Métricas**: No todas las métricas son relevantes para todos los casos de uso
4. **Comparación**: Los frameworks pueden dar resultados diferentes - considerar el promedio
5. **Performance**: Para datasets grandes, considerar evaluación por lotes

## 🆘 Soporte

Para preguntas o problemas, por favor abrir un issue en el repositorio.
