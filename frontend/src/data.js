const fallbackQuestions = [
  {
    question: 'How much is the equipment stipend and how long do I have to use it?',
    reference_answer: 'The equipment stipend is $600, and it must be used within 60 days of remote work approval.',
    generated_answer: 'The equipment stipend is **$600**, and it must be used **within 60 days** of your remote-work approval.',
    retrieved_context: [
      'Section 3: Equipment Policy\nThe company provides a one-time equipment stipend of $600 for remote employees to purchase a monitor, chair, or desk. This stipend can only be claimed once per employee and must be used within 60 days of remote work approval. Laptops are provided directly by IT and are not covered under this stipend.'
    ],
    judge_scores: { faithfulness: 5, relevance: 5, reasoning: 'Fallback answer loaded locally because backend is unavailable.' }
  }
]

export async function loadPipelineData() {
  try {
    const response = await fetch('http://localhost:8000/api/results')
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}))
      throw new Error(detail.error ?? 'Backend not available')
    }
    const payload = await response.json()
    if (payload.error) throw new Error(payload.error)
    return payload
  } catch (error) {
    return {
      a: fallbackQuestions,
      b: fallbackQuestions,
      error: error.message,
    }
  }
}

export const fallbackPipelineData = fallbackQuestions
