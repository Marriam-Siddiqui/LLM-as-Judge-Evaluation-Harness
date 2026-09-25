from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from pipeline_a import get_pipeline_a
from pipeline_b import get_pipeline_b
from golden_qa import GOLDEN_QA
from judge import judge_answer, judge_retrieval

load_dotenv()

app = FastAPI(title='RAG Eval Backend')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


def run_pipeline(pipeline_name, rag_chain):
    results = []
    for item in GOLDEN_QA:
        question = item['question']
        reference_answer = item['reference_answer']
        response = rag_chain.invoke({'input': question})
        generated_answer = response['answer']
        retrieved_context = [doc.page_content for doc in response['context']]

        # Judge 1: faithfulness + relevance of the generated answer
        answer_scores = judge_answer(question, retrieved_context, generated_answer)

        # Judge 2: context_precision + context_recall of retrieval itself
        retrieval_scores = judge_retrieval(question, retrieved_context, reference_answer)

        results.append({
            'question': question,
            'reference_answer': reference_answer,
            'generated_answer': generated_answer,
            'retrieved_context': retrieved_context,
            'judge_scores': {**answer_scores, **retrieval_scores}
        })
    return results


@app.get('/api/health')
def health():
    return {'status': 'ok'}


@app.get('/api/results')
def results():
    try:
        pipeline_a = get_pipeline_a()
        pipeline_b = get_pipeline_b()
        return {
            'a': run_pipeline('Pipeline A', pipeline_a),
            'b': run_pipeline('Pipeline B', pipeline_b),
        }
    except Exception as exc:
        return JSONResponse(status_code=500, content={'error': str(exc)})


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('backend:app', host='0.0.0.0', port=8000, reload=True)