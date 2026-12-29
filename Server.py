from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_core.output_parsers import StrOutputParser;
from dotenv import load_dotenv
load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)
model=ChatHuggingFace(llm=llm)

# loading the text from yt api
video_id = "Gfr50f6ZBvo" # only the ID, not full URL
try:
   ytt_api = YouTubeTranscriptApi()
   transcript_list = ytt_api.fetch(video_id, languages=["en"])

   transcript = " ".join(chunk.text for chunk in transcript_list)

except TranscriptsDisabled:
    print("No captions available for this video.")

# splitting the text
text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200);
chunks=text_splitter.create_documents([transcript]);

# storing the embeddings of transcript
embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction"
)
vector_store=FAISS.from_documents(chunks,embeddings);

# retrieving
retriever=vector_store.as_retriever(search_type="similarity",search_kwargs={"k":4})

question = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
# retrieved_docs= retriever.invoke(question)

# making a string of retrieved documents
# context="\n\n".join(docs.page_content for docs in retrieved_docs);

# creating dynamic prompt
prompt=PromptTemplate(
    template= """You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables=['context','question']
)

# creating final prompt
# final_prompt=prompt.invoke({'context':context, 'question':question})

# result=model.invoke(final_prompt);
# print(result.content);

# Making Chain
def format_docs(retrieved_docs):
    return "\n\n".join(docs.page_content for docs in retrieved_docs);

parallel_chain=RunnableParallel({
    'context':retriever|RunnableLambda(format_docs),
    'question':RunnablePassthrough()
 })
 
parser = StrOutputParser()
# Making main chain 
main_chain=parallel_chain|prompt|model|parser;
print(main_chain.invoke(question))