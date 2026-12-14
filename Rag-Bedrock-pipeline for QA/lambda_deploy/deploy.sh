#!/bin/bash
# ============================================================
# Deploy RAG Bedrock Pipeline to AWS (Lambda + API Gateway + S3)
# ============================================================
# Prerequisites:
#   - AWS CLI configured (aws configure)
#   - AWS SAM CLI installed (pip install aws-sam-cli)
#   - S3 bucket created for FAISS index
#   - Bedrock model access enabled in your AWS region
# ============================================================

set -e

# Configuration
S3_BUCKET="${1:?Usage: ./deploy.sh <s3-bucket-name> [aws-region]}"
AWS_REGION="${2:-us-east-1}"
STACK_NAME="rag-bedrock-pipeline"
S3_INDEX_PREFIX="rag-bedrock/faiss-index"

echo "============================================"
echo "  RAG Bedrock Pipeline — AWS Deployment"
echo "============================================"
echo "S3 Bucket:  $S3_BUCKET"
echo "Region:     $AWS_REGION"
echo "Stack:      $STACK_NAME"
echo "============================================"

# Step 1: Upload FAISS index to S3
echo ""
echo "[Step 1/4] Uploading FAISS index to S3..."
FAISS_DIR="../knowledge_base/faiss_index"
if [ ! -f "$FAISS_DIR/index.faiss" ]; then
    echo "ERROR: FAISS index not found at $FAISS_DIR"
    echo "Run 'python main.py --ingest' first to build the index."
    exit 1
fi

aws s3 cp "$FAISS_DIR/index.faiss" "s3://$S3_BUCKET/$S3_INDEX_PREFIX/index.faiss" --region "$AWS_REGION"
aws s3 cp "$FAISS_DIR/index.pkl" "s3://$S3_BUCKET/$S3_INDEX_PREFIX/index.pkl" --region "$AWS_REGION"
echo "FAISS index uploaded."

# Step 2: SAM Build
echo ""
echo "[Step 2/4] Building Lambda package with SAM..."
cd "$(dirname "$0")"
sam build --template-file template.yaml --region "$AWS_REGION"

# Step 3: SAM Deploy
echo ""
echo "[Step 3/4] Deploying to AWS..."
sam deploy \
    --stack-name "$STACK_NAME" \
    --region "$AWS_REGION" \
    --capabilities CAPABILITY_IAM \
    --parameter-overrides \
        S3BucketName="$S3_BUCKET" \
        S3IndexPrefix="$S3_INDEX_PREFIX" \
    --resolve-s3 \
    --no-confirm-changeset

# Step 4: Get the API endpoint
echo ""
echo "[Step 4/4] Deployment complete!"
echo ""
API_URL=$(aws cloudformation describe-stacks \
    --stack-name "$STACK_NAME" \
    --region "$AWS_REGION" \
    --query "Stacks[0].Outputs[?OutputKey=='ApiEndpoint'].OutputValue" \
    --output text)

echo "============================================"
echo "  API Endpoint: $API_URL"
echo "============================================"
echo ""
echo "Test it:"
echo "  curl -X POST $API_URL \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"query\": \"How to generate synthetic test data?\"}'"
