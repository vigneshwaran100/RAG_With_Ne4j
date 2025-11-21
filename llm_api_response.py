from datetime import datetime

def create_api_response(status, data=None, error=None, message=None, metadata=None):
    """
    Create a standardized API response for Postman.
    
    Args:
        status: The status of the API call (success/error)
        data: The main response data
        error: Error message if any
        message: Human readable message
        metadata: Additional metadata like counts, file info
    
    Returns: 
        A standardized response dictionary
    """
    response = {
        "status": status,
        "timestamp": datetime.now().isoformat(),
        "message": message
    }

    # Add data if provided
    if data is not None:
        response["data"] = data

    # Add error if provided
    if error is not None:
        response["error"] = error

    # Add metadata if provided
    if metadata is not None:
        response["metadata"] = metadata

    return response


# Helper function for common response patterns
def success_response(data=None, message="Operation completed successfully", metadata=None):
    return create_api_response(
        status="success",
        data=data,
        message=message,
        metadata=metadata
    )


def error_response(error="An error occurred", message=None, metadata=None):
    return create_api_response(
        status="error", 
        error=error,
        message=message or error,
        metadata=metadata
    )