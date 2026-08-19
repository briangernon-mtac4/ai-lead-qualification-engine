pythonimport os
import json
from openai import OpenAI

# Initialize the client (looks for OPENAI_API_KEY environment variable)
client = OpenAI()

def analyze_lead_infrastructure(company_name, company_profile):
    """
    Evaluates a prospect company profile to determine AI infrastructure 
    and open-source model optimization fit.
    """
    prompt = f"""
    You are an automated technical sales qualification assistant. 
    Analyze the following company profile and determine if they use open-source 
    machine learning models or require intensive AI cloud infrastructure.

    Company Name: {company_name}
    Company Profile: {company_profile}

    Provide the output in standard JSON with the following keys:
    1. 'fit_score': An integer from 1 to 10.
    2. 'technical_buyer_persona': Target titles to cross-sell (e.g., CTO, ML Engineer).
    3. 'qualification_rationale': A brief explanation of why this company is a fit.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={ "type": "json_object" },
            messages=[
                {"role": "system", "content": "You are a precise data pipeline qualification tool."},
                {"role": "user", "content": prompt}
            ]
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        return {"error": f"Failed to parse lead infrastructure: {str(e)}"}

if __name__ == "__main__":
    # Test data representing a target modern mid-market engineering account
    sample_company = "Nexus Tech Analytics"
    sample_description = "Building next-gen predictive supply chain tools using open-source Llama-3 models deployed via custom cloud instances."
    
    print(f"--- Running Infrastructure Qualification Discovery for: {sample_company} ---\n")
    qualification_insight = analyze_lead_infrastructure(sample_company, sample_description)
    print(json.dumps(qualification_insight, indent=4))
