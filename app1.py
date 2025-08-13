import json

import gradio as gr

from insurance_calculator import InsuranceCalculator


def process_fhir_data(uploaded_file):
    if not uploaded_file:
        return "No file uploaded", None, None, None

    try:
        with open(uploaded_file.name, 'r') as f:
            fhir_bundle = json.load(f)

        calculator = InsuranceCalculator(fhir_bundle)
        is_eligible, reasons = calculator.check_eligibility()
        premium_info = calculator.calculate_premium()  # This now returns tuple

        eligibility_status = "✅ Eligible for Insurance" if is_eligible else "❌ Not Eligible for Insurance"
        
        # Handle premium calculation and risk factors
        if is_eligible and premium_info:
            premium_amount, risk_factors = premium_info
            premium_display = f"${premium_amount:.2f}"
            risk_factors = risk_factors if risk_factors else ["No risk factors affecting premium"]
        else:
            premium_display = "Not calculated (ineligible)"
            risk_factors = []

        return eligibility_status, premium_display, reasons if reasons else ["No disqualifications"], risk_factors

    except Exception as e:
        return f"Error: {str(e)}", None, None, None


with gr.Blocks(title="Insurance Calculator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🩺 Insurance Eligibility & Premium Calculator")
    gr.Markdown(
        "Upload a FHIR bundle (JSON format) to analyze insurance eligibility and calculate premiums")

    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="Step 1: Upload FHIR Bundle",
                                 file_types=[".json"],
                                 type="filepath")
            submit_btn = gr.Button("Analyze", variant="primary")

        with gr.Column():
            eligibility = gr.Textbox(
                label="Eligibility Status", interactive=False)
            premium = gr.Textbox(
                label="Calculated Monthly Premium", interactive=False)

            with gr.Accordion("View Disqualifying Factors", open=False):
                disqualifiers = gr.JSON(label="Disqualification Reasons")

            with gr.Accordion("View Risk Factors", open=False):
                risk_factors = gr.JSON(label="Factors Affecting Premium")

    submit_btn.click(
        fn=process_fhir_data,
        inputs=file_input,
        outputs=[eligibility, premium, disqualifiers, risk_factors]
    )

    # gr.Examples(
    #     examples=[
    #         ["example_fhir_bundle.json"],  # Add example FHIR files
    #     ],
    #     inputs=file_input,
    #     outputs=[eligibility, premium, disqualifiers, risk_factors],
    #     fn=process_fhir_data,
    #     cache_examples=True,
    #     label="Click any example below to get started"
    # )

if __name__ == "__main__":
    demo.launch(share=True)
