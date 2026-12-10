# Presenting the technical approach

Original portfolio free-text evidence by Tihomira Miteva, version 1, 15 November 2026. [Portfolio source](https://portfolio.drieam.app/portfolio/evidence/2319261/versions/latest).

## Evidence description

I presented the technical approach behind the IBCS Rule Checker, including the model choices, proposed workflow and role of annotated data. I include this evidence to show how I explain technical decisions clearly and connect them to the project's goal of identifying visual clutter in charts. It supports Professional Standard through technical communication and Designing through explaining the proposed solution.

## My contribution

I presented the technical side of the IBCS Rule Checker group project. I used the first-demo presentation to explain the approach behind detecting visual clutter in charts and how the proposed parts of the system connect.

## What I explained

I connected the technical approach to the project goal: helping reviewers identify possible violations of IBCS Rule A and locate the relevant elements in a dashboard screenshot. I used the scope of four visual sub-rules to explain what the solution should check.

I explained the comparison between object detection and other approaches. The presentation identifies YOLO as the initial object-detection choice because it can locate several types of chart elements and return bounding boxes. Faster R-CNN and SSD are comparison options. A font classifier and rule-based checks have supporting roles in the proposed solution.

I used the proposed architecture to explain how detection could connect to rule checks and user feedback. The presentation separates the initial YOLO pilot from later additions such as OCR, rule logic and a font classifier. I treat these later additions as planned work rather than completed features.

## Data preparation and the demo

I used the dataset targets and next-sprint plan to explain why annotation is needed before training and evaluation. I connected this to my work setting up Roboflow, defining the annotation classes and rules, and distributing the annotation tasks.

I used the concept demo to show the intended type of output: identifying a possible violation, explaining why the element adds clutter and suggesting an improvement. The slide labels this as a mock-up of the target version, so I distinguish it from a validated working system.

## Why I include this evidence

I include this presentation contribution to show how I communicate technical choices in relation to a real project problem. I explain the reasoning behind the proposed approach and make the development steps understandable. This supports Professional Standard through technical communication and Designing through explaining the proposed models and workflow.

## Supporting evidence

I connect this presentation to my model-choice research, pipeline diagram and [Roboflow workspace](https://app.roboflow.com/tihomiras-workspace/ibcs-rule-checker/annotate). These items provide the research, design and data-preparation context behind the technical explanation.

[Original first-demo slide deck](../presentation/first-demo-group-2.pptx).
