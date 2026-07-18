from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
load_dotenv()



embedding_model= MistralAIEmbeddings()
vectorstore = Chroma( persist_directory="chroma_db",
                     embedding_function= embedding_model,
                     )

#retreiver = vectorstore.as_retriever (search_type="mmr",
                                      #search_kwargs={ "k":4,"fetch_k":10,"lambda_mult":0.5})

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

llm=ChatMistralAI(model="mistral-small-2506")
#prompt template
prompt=ChatPromptTemplate.from_messages([("system","""you are a helpful AI assistant. 
                                          Use ONLY the provided context to answer the question.
                                          If the answer isnt present in context ,
                                          say :I could not find the answer in doc"""),
                                          ("human","""Context:{context}
                                           Question:{question}""")])
print ("RAG system created")

print("press 0 to exit")

while True :
    query = input("You:")
    if query=="0":
        break
    docs=retriever.invoke(query)

    context="\n\n".join([doc.page_content for doc in docs])

    final_prompt=prompt.invoke({"context":context,
                                "question": query})
    
    response=llm.invoke(final_prompt)

    print(f"\n AI:{response.content}")