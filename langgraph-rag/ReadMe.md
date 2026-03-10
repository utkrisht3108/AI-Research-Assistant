# 3 - LangGraph RAG Application

1. This repository contains the code for a LangGraph RAG application that communicates with Milvus and containerizes the LangGraph application.
2. Before using it, update your Google AI Studio API Key in addition to your Milvus service IP address and Port number in the format: `http://yourMilvusServiceIP:19530`.
3. To use it, upload the entire folder (langgraph-rag) to your Google Cloud CLI environment.
4. In the Google Cloud CLI, navigate to the langgraph-rag/ directory.
5. Make sure your Google Cloud account has the Artifact Registry Admin and Storage Admin roles. Also, enable the `Artifact Registry API`.
6. Authenticate your Google Cloud CLI account by running `gcloud auth login` and follow the prompts.
7. Authenticate Docker with Artifact registry by running `gcloud auth configure-docker` and follow the prompts.
8. In the Google Cloud CLI, build and push your Docker image using the following command (and note the ending period) `gcloud builds submit --tag gcr.io/yourGoogleProjectID/langgraph-rag:1.0 .`
9. From the Google Cloud UI, navigate to the Artifact registry and locate your image (with the exact tag/version).
10. Click `Deploy to GKE` to deploy your image to GKE. 
11. Use a proper deployment name that doesn't include spaces or special characters.
12. Use the default namespace for the deployment.
13. Select User-managed nodes for the deployment.
14. In the "Container Details" section, add an environment variable named `MILVUS_URI` with your Milvus Service IP and port (e.g., `http://35.224.251.80:19530`)
15. In the Expose section, configure the port mapping to map port `80` to target port `8000`.
16. If deployed successfully, the deployment should display a green checkmark. 
17. If your Milvus IP address changes, delete the LangGraph service first, then the LangGraph deployment, and redeploy the application starting from Step 9.