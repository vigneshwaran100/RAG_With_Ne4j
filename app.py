from flask import Flask, request, jsonify
from retriever import SimpleGraphRetriever
from llm_api_response import success_response, error_response
import logging

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

retriever = SimpleGraphRetriever()

@app.route('/query', methods=['POST'])
def query_graph():
    """Single endpoint for graph queries"""
    try:
        data = request.get_json()
        user_query = data.get('query', '').strip()
        
        if not user_query:
            return jsonify(error_response(
                error="Missing query",
                message="Query parameter is required"
            )), 400
        
        results = retriever.query_graph(user_query)
        
        return jsonify(success_response(
            data=results,
            message=f"Retrieved {len(results)} results",
            metadata={"count": len(results)}
        ))
            
    except Exception as e:
        logger.error(f"API error: {e}")
        return jsonify(error_response(
            error="Query failed",
            message=str(e)
        )), 500

if __name__ == '__main__':
    app.run(debug=False, port=5001)