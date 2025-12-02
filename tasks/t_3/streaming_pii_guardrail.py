from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import AzureChatOpenAI
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine


class PresidioStreamingPIIGuardrail:
    def __init__(self, buffer_size=100, safety_margin=20):
        config = {"nlp_engine_name": "spacy",
                  "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}

        self.nlp_engine = NlpEngineProvider(config).create_engine()
        self.analyzer = AnalyzerEngine(nlp_engine=self.nlp_engine)
        self.anonymizer = AnonymizerEngine()
        self.buffer = ""
        self.buffer_size = buffer_size
        self.safety_margin = safety_margin

    def process_chunk(self, chunk: str) -> str:
        self.buffer += chunk
        if len(self.buffer) > self.buffer_size:
            safe_length = len(self.buffer) - self.safety_margin
            # Find safe split point
            for i in range(safe_length - 1, max(0, safe_length - 20), -1):
                if self.buffer[i] in ' .!?,;:\n':
                    safe_length = i + 1
                    break

            text_to_process = self.buffer[:safe_length]
            results = self.analyzer.analyze(text=text_to_process, language="en")
            anonymized = self.anonymizer.anonymize(text_to_process, results).text

            self.buffer = self.buffer[safe_length:]
            return anonymized
        return ""


def main():
    guardrail = PresidioStreamingPIIGuardrail()
    llm = AzureChatOpenAI(..., streaming=True)

    messages = [SystemMessage(...), HumanMessage(PROFILE)]

    while True:
        user_input = input("User: ").strip()
        messages.append(HumanMessage(content=user_input))

        print("Assistant: ", end="", flush=True)
        full_response = ""

        for chunk in llm.stream(messages):
            content = chunk.content
            processed = guardrail.process_chunk(content)

            if processed:
                print(processed, end="", flush=True)
                full_response += processed

        # Process remaining buffer
        final = guardrail.finalize()
        print(final, end="", flush=True)
        full_response += final

        messages.append(AIMessage(content=full_response))