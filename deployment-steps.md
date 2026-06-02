# Deployment Summary: Law RAG to Azure App Service via Azure DevOps

## Infrastructure Created
- **Resource Group**: `IITGN-4` (existing)
- **App Service Plan**: `lawrag-plan` (B1 Basic, Linux)
- **App Service**: `RAG-Law` at `https://rag-law.azurewebsites.net`
- **Azure DevOps Project**: `law-rag` at `https://dev.azure.com/brysongracias/law-rag`
- **Azure DevOps Repo**: `law-rag` (pushed from local)
- **Azure DevOps Pipeline**: `Law-RAG-CICD` (from `azure-pipelines.yml`)
- **Service Connection**: `Azure for Students` (ARM connection for deployment)

## Steps Performed

### 1. Azure App Service Setup
```bash
# Check Azure login
az account show

# Create B1 Linux plan (Free tier had quota issues)
az appservice plan create --name lawrag-plan --resource-group IITGN-4 --sku B1 --is-linux

# Create web app
az webapp create --name RAG-Law --resource-group IITGN-4 --plan lawrag-plan --runtime "PYTHON:3.12"

# Configure Python runtime and startup command
az webapp config set --name RAG-Law --resource-group IITGN-4 --linux-fx-version "PYTHON|3.12" --startup-file "uvicorn app.main:app --host 0.0.0.0 --port 8000"

# Set environment variables
az webapp config appsettings set --name RAG-Law --resource-group IITGN-4 --settings NVIDIA_API_KEY="<key>" SCM_DO_BUILD_DURING_DEPLOYMENT=true
```

### 2. Azure DevOps Setup
```bash
# Create DevOps project
az devops project create --name law-rag --description "Law RAG project" --process "Agile"

# List repo URL
az repos list --project law-rag

# Push local repo to Azure DevOps via SSH
git remote add azure git@ssh.dev.azure.com:v3/brysongracias/law-rag/law-rag
git push -u azure master

# Create service connection (ARM)
az devops service-endpoint create --project law-rag --type azurerm --name "Azure for Students" --service-endpoint-configuration endpoint.json

# Create pipeline from YAML
az pipelines create --name "Law-RAG-CICD" --project law-rag --repository law-rag --repository-type tfsgit --branch master --yaml-path azure-pipelines.yml
```

### 3. Pipeline (azure-pipelines.yml)
- **Build Stage**: Installs Python 3.12, prepares deployment package (app/, knowledgebase/, requirements.txt, .env)
- **Deploy Stage**: Uses `AzureWebApp@1` with zip-deploy to deploy to `RAG-Law` app service

### Current Status
- Build pipeline run #56 completed successfully (both Build and Deploy stages)
- App is deployed at `https://rag-law.azurewebsites.net`
- App returns 503 (Application Error) — likely needs diagnostics via Azure Portal or log inspection
